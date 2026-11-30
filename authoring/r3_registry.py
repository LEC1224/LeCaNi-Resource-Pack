"""Follow effective blockstates and item selectors into geometry and atlas sprite IDs."""
import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

BASE = "assets/minecraft/"


def resource(id_):
    namespace, sep, key = id_.partition(":")
    if sep and namespace != "minecraft":
        raise ValueError(id_)
    return key if sep else namespace


def verify_registry(out, van, write=False):
    available = set(van.names)
    available.update(p.relative_to(out).as_posix() for p in (out / BASE).rglob("*") if p.is_file())

    @lru_cache(None)
    def obj(path):
        assert path in available, path
        return json.loads((out / path).read_bytes()) if (out / path).is_file() else van.obj(path)

    generated = {"missingno"}
    for atlas in sorted(k for k in available if k.startswith(BASE + "atlases/") and k.endswith(".json")):
        for rule in obj(atlas)["sources"]:
            kind = resource(rule["type"])
            if kind == "paletted_permutations":
                for tex in rule["textures"]:
                    for permutation in rule["permutations"]:
                        generated.add(resource(tex) + rule.get("separator", "_") + permutation)
            if kind == "single" and "sprite" in rule:
                generated.add(resource(rule["sprite"]))
            if kind == "unstitch":
                generated.update(resource(r["sprite"]) for r in rule["regions"])
            if kind == "directory":
                source = BASE + "textures/" + rule["source"] + "/"
                generated.update(rule["prefix"] + k[len(source):-4] for k in available
                                 if k.startswith(source) and k.endswith(".png"))

    @lru_cache(None)
    def geometry(id_):
        key = resource(id_)
        if key.startswith("builtin/"):
            return {}, ()
        raw = obj(BASE + "models/" + key + ".json")
        textures, faces = geometry(raw["parent"]) if "parent" in raw else ({}, ())
        textures = dict(textures, **raw.get("textures", {}))
        if "elements" in raw:
            faces = tuple("#" + f["texture"].lstrip("#") for e in raw["elements"] for f in e["faces"].values())
        return textures, faces

    @lru_cache(None)
    def sprites(model):
        aliases, faces = geometry(model)
        used = set()
        for slot in tuple(aliases.values()) + faces:
            seen = set()
            while slot.startswith("#"):
                assert slot not in seen, (model, slot)
                seen.add(slot)
                slot = aliases[slot[1:]]
            sprite = resource(slot)
            path = BASE + "textures/" + sprite + ".png"
            assert path in available or sprite in generated, (model, sprite)
            used.add(sprite)
        return used

    def item_layers(node):
        if isinstance(node, list):
            for child in node:
                yield from item_layers(child)
        if not isinstance(node, dict):
            return
        kind = resource(node.get("type", ""))
        if kind == "model" and "model" in node and isinstance(node["model"], str):
            yield "geometry", node["model"]
        if kind == "special":
            yield "geometry", node["base"]
            yield "renderer", resource(node["model"]["type"])
        for value in node.values():
            if isinstance(value, (dict, list)):
                yield from item_layers(value)

    records = []
    totals = Counter()
    seen_models, seen_sprites = set(), set()
    for group in ("blockstates", "items"):
        prefix = BASE + group + "/"
        for key in sorted(k for k in available if k.startswith(prefix) and k.endswith(".json")):
            model_ids, renderers = set(), set()
            data = obj(key)
            if group == "items":
                for kind, value in item_layers(data["model"]):
                    (model_ids if kind == "geometry" else renderers).add(value)
            else:
                values = list(data.get("variants", {}).values()) + [p["apply"] for p in data.get("multipart", [])]
                for options in values:
                    for rule in options if isinstance(options, list) else [options]:
                        assert isinstance(rule.get("weight", 1), int) and rule.get("weight", 1) > 0, key
                        model_ids.add(rule["model"])
            seen_models.update(resource(m) for m in model_ids)
            named = set().union(*(sprites(m) for m in model_ids)) if model_ids else set()
            seen_sprites.update(named)
            totals[group] += 1
            if renderers:
                totals["items_using_special_renderers"] += 1
            records.append((group, key[len(prefix):-5], len(model_ids), len(named), " ".join(sorted(renderers))))
    report = out / "authoring/r3-registry-audit.csv"
    header = ("registry", "name", "geometry_models", "atlas_sprites", "special_renderers")
    if write:
        with report.open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)
    else:
        with report.open(encoding="utf8") as stream:
            assert list(csv.reader(stream)) == [list(header)] + [[str(v) for v in row] for row in records]
    return dict(totals, geometry_models=len(seen_models), atlas_sprites=len(seen_sprites))
