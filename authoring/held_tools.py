"""Build stepped cross sections directly from the illustrated inventory silhouettes."""
import json
from itertools import groupby

import cv2
import numpy as np
from PIL import Image


TIERS = ("wooden", "stone", "copper", "iron", "golden", "diamond", "netherite")
TOOLS = ("sword", "pickaxe", "axe", "shovel", "hoe")
HAND_VIEWS = ("firstperson_righthand", "firstperson_lefthand",
              "thirdperson_righthand", "thirdperson_lefthand")
DEPTHS = (0, .18, .32, .46, .64, .84, .96)
MODEL_DIR = "assets/minecraft/models/item/lecani_held"


def cross_section(image, tool):
    mask = np.asarray(image.convert("RGBA"))[:, :, 3] >= 128
    height, width = mask.shape
    assert (height, width) == (64, 64)
    distance = cv2.distanceTransform(np.pad(mask.astype("uint8"), 1),
                                     cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.indices(mask.shape)
    along = (x + 63 - y) / 126
    grip = (along < (.44 if tool == "sword" else .57)) & (abs(x + y - 63) < 13)
    level = 1 + (distance > 1.5).astype(int) + (distance > 3).astype(int)
    level += grip * ((distance > 1).astype(int) + (distance > 2).astype(int))
    if tool != "sword":
        socket = (along > .53) & (distance > 4)
        level += socket * 2 + (socket & (distance > 6))
    return np.where(mask, np.minimum(level, len(DEPTHS) - 1), 0)


def rectangles(levels):
    active = {}
    for y, row in enumerate(np.vstack([levels, np.zeros((1, levels.shape[1]), int)])):
        spans = {}
        x = 0
        for level, values in groupby(row):
            end = x + sum(1 for _ in values)
            if level:
                key = (x, end, int(level))
                spans[key] = active.get(key, y)
            x = end
        for (x0, x1, level), top in active.items():
            if (x0, x1, level) not in spans:
                yield x0, top, x1, y, level
        active = spans


def elements(levels):
    padded = np.pad(levels, 1)
    result = []
    for x, y, right, bottom, level in rectangles(levels):
        u, v, u1, v1 = x / 4, y / 4, right / 4, bottom / 4
        half = DEPTHS[level] / 2
        uv = {"south": [u, v, u1, v1], "north": [u1, v, u, v1]}
        # Sample the illustrated edge texels continuously along each visible bevel.
        edges = [
            ("west", padded[y+1:bottom+1, x], [u+.125, v, u+.125, v1]),
            ("east", padded[y+1:bottom+1, right+1], [u1-.125, v, u1-.125, v1]),
            ("up", padded[y, x+1:right+1], [u, v+.125, u1, v+.125]),
            ("down", padded[bottom+1, x+1:right+1], [u, v1-.125, u1, v1-.125]),
        ]
        for face, neighbor, strip in edges:
            if (neighbor < level).any():
                uv[face] = strip
        result.append({"from": [u, 16-v1, round(8-half, 3)],
                       "to": [u1, 16-v, round(8+half, 3)],
                       "faces": {side: {"uv": coords, "texture": "#tool"} for side, coords in uv.items()}})
    return result


def write_tools(out, van, write_json):
    placement = van.obj("assets/minecraft/models/item/handheld.json")["display"]
    count = 0
    for tier in TIERS:
        for tool in TOOLS:
            name = tier + "_" + tool
            tex = "item/" + name
            bitmap = Image.open(out / ("assets/minecraft/textures/" + tex + ".png"))
            geometry = {"ambientocclusion": False, "textures": {"tool": "minecraft:"+tex,
                        "particle": "minecraft:"+tex}, "display": placement,
                        "elements": elements(cross_section(bitmap, tool))}
            # Store one cuboid per line to keep large silhouette models readable.
            path = out / MODEL_DIR / (name+".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            parts = geometry.pop("elements")
            header = json.dumps(geometry, indent=2)[:-2]
            path.write_text(header + ',\n  "elements": [\n    ' +
                            ',\n    '.join(json.dumps(part, separators=(",", ":")) for part in parts) +
                            '\n  ]\n}\n', encoding="utf8")
            item = "assets/minecraft/items/" + name + ".json"
            definition = van.obj(item)
            definition["model"] = {"type": "minecraft:select", "property": "minecraft:display_context",
                "cases": [{"when": list(HAND_VIEWS), "model": {"type": "minecraft:model",
                           "model": "minecraft:item/lecani_held/"+name}}], "fallback": definition["model"]}
            write_json(out / item, definition)
            count += 1
    return count
