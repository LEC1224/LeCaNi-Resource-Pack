"""Build and verify the Java 1.21.11 inventory atlas and hand-only model overrides."""
import argparse
import copy
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from held_tools import HAND_VIEWS, TIERS, TOOLS
from r3_items_art import APPROVED, HERE, art
from r3_items_depth import (APPROVED_TOOLS, DEFS, MODELS, PREFIX, TEX, canonical, make_depth,
                            model_layers, original_leaf, profile, rid_path, sections, walk_model)


def catalog(van):
    textures=sorted(p for p in van.names if p.startswith(TEX+"item/") and p.endswith(".png"))
    definitions=sorted(p for p in van.names if p.startswith(DEFS) and p.endswith(".json"))
    return textures,definitions


def earlier_method(name):
    if name.endswith("_door"):
        return "native two-block joinery and cutout artwork"
    if (HERE/"masters/items"/(name+".png")).is_file():
        return "server inventory illustration"
    if name=="oak_sign":
        return "server legacy asset on current UV layout"
    if name in {"diamond","iron_ingot","gold_ingot"} or name in {
            tier+"_"+tool for tier in TIERS for tool in TOOLS+("spear",)}:
        return "illustrated material-tier equipment or resource"
    return ""


def native_disposition(van, path, definition):
    leaves=list(walk_model(definition))
    refs=[canonical(node["model"]) for node in leaves]
    raw=json.dumps(definition)
    if '"minecraft:special"' in raw:
        return "native special renderer and state dispatch"
    if any("minecraft:block/" in model for model in refs):
        return "block mesh and its material bindings"
    if any(not model_layers(van,model) for model in refs):
        return "native model geometry or multicomponent renderer"
    if '"minecraft:bundle/selected_item"' in raw:
        return "component-dependent bundle compositor"
    if any("trim" in model for model in refs):
        return "registered equipment and trim layers"
    return "inventory illustration and original item state dispatch"


def build_items(out, van, source):
    out=Path(out)
    textures,definitions=catalog(van)
    rows=[]
    for path in textures:
        name=Path(path).stem
        raw=van.image(path)
        artwork,method=art(name,raw,earlier_method(name))
        file=out/path
        if artwork is not None:
            if artwork.size!=(raw.width*4,raw.height*4):
                raise ValueError("Incorrect texture size: "+path)
            file.parent.mkdir(parents=True,exist_ok=True)
            artwork.save(file,compress_level=6)
        with Image.open(file) as im:
            dims="{}x{}".format(*im.size)
        rows.append(("texture",path,method,dims))
    authored,leaves,geometries=make_depth(out,van,definitions)
    for path in definitions:
        name=Path(path).stem
        if path in authored:
            shape,count=authored[path]
            method="variable-depth "+shape
            detail=str(count)+" held model state(s)"
        elif name in APPROVED_TOOLS:
            method="approved tapered tool"
            detail="4 hand contexts"
        else:
            method=native_disposition(van,path,van.obj(path))
            detail=""
        rows.append(("item_definition",path,method,detail))
    audit=out/"authoring/r3-item-audit.csv"
    audit.parent.mkdir(parents=True,exist_ok=True)
    with audit.open("w",newline="",encoding="utf8") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(("kind","resource","treatment","detail"));writer.writerows(rows)
    return {"item_textures":len(textures),"item_definitions":len(definitions),"illustrated_or_repainted":sum(
        r[2] not in APPROVED and r[2]!="registered interface symbol" for r in rows if r[0]=="texture"),
        "new_held_items":len(authored),"new_held_states":leaves,"distinct_new_geometry":geometries,
        "approved_held_tools":len(APPROVED_TOOLS)}


def read_json(path):
    return json.loads(path.read_bytes())


def verify_items(out, van):
    out=Path(out)
    textures,definitions=catalog(van)
    with (out/"authoring/r3-item-audit.csv").open(encoding="utf8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==len(textures)+len(definitions)
    assert {r["resource"] for r in rows}==set(textures+definitions)
    for path in textures:
        vanilla=van.image(path)
        with Image.open(out/path) as actual:
            assert actual.size==(vanilla.width*4,vanilla.height*4),path
            alpha=actual.convert("RGBA").getchannel("A")
            assert (alpha.getbbox() is None)==(vanilla.getchannel("A").getbbox() is None),path
    completed={}
    geometries=set()
    item_count=0
    for row in rows:
        if not row["treatment"].startswith("variable-depth "):
            continue
        path=row["resource"]
        shape=profile(Path(path).stem)
        actual=read_json(out/path)
        vanilla=van.obj(path)
        context=actual["model"]
        assert context["property"]=="minecraft:display_context" and context["type"]=="minecraft:select",path
        assert context["fallback"]==vanilla["model"] and context["cases"][0]["when"]==list(HAND_VIEWS),path
        held=copy.deepcopy(context["cases"][0]["model"])
        actual["model"]=held
        for node in walk_model(held):
            rid=node["model"]
            if not rid.startswith(PREFIX):
                continue
            node["model"]=original_leaf(rid)
            if rid in completed:
                continue
            doc=read_json(out/rid_path(rid))
            sprites,display=model_layers(van,node["model"])
            assert doc["display"]==display and all(doc["textures"]["layer"+str(i)]==s for i,s in enumerate(sprites)),rid
            geometry=doc["parent"]
            el=read_json(out/rid_path(geometry))["elements"]
            images=[]
            for t in sprites:
                with Image.open(out/(TEX+t.split(":")[-1]+".png")) as im:
                    images.append(im.convert("RGBA"))
            expected,slot=sections(images,shape)
            h,w=expected.shape
            mask=np.zeros((h,w),dtype=np.uint8)
            tint=np.zeros((h,w),dtype=np.uint8)
            depths=set()
            for part in el:
                x0,y0,z0=part["from"];x1,y1,z1=part["to"]
                x0,x1=round(x0*w/16),round(x1*w/16)
                y0,y1=round(h-y1*h/16),round(h-y0*h/16)
                assert x0<x1 and y0<y1 and 0<z0<8<z1<16 and not mask[y0:y1,x0:x1].any(),rid
                mask[y0:y1,x0:x1]=1
                depths.add(round(z1-z0,3))
                face=part["faces"]["south"]
                tint[y0:y1,x0:x1]=face["tintindex"]+1
                assert face["texture"]=="#layer"+str(face["tintindex"]),rid
            assert np.array_equal(mask,expected>0) and np.array_equal(slot,tint),rid
            assert len(depths)>1,rid
            completed[rid]=len(el);geometries.add(geometry)
        assert actual==vanilla,path
        item_count+=1
    for name in ("bow","crossbow","brush","fishing_rod","clock","compass","recovery_compass","potion","lingering_potion",
                 "mace","shears","flint_and_steel","iron_spear","firework_rocket"):
        assert (out/(DEFS+name+".json")).is_file(),name
    return {"item_texture_count":len(textures),"item_registry_count":len(definitions),"new_variable_depth_items":item_count,
            "new_held_states":len(completed),"distinct_new_geometry":len(geometries),
            "largest_mesh_cuboids":max(completed.values())}


if __name__=="__main__":
    from build import OUTPUT, Vanilla
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--out",default=OUTPUT,type=Path)
    args=parser.parse_args()
    prism=Path(os.environ["APPDATA"])/"PrismLauncher"
    van=Vanilla(prism/"libraries/com/mojang/minecraft/1.21.11/minecraft-1.21.11-client.jar",prism/"assets")
    if not args.verify_only:
        print(json.dumps(build_items(args.out,van,OUTPUT.parent/"LeCaNi_Resource_Pack")),flush=True)
    print(json.dumps(verify_items(args.out,van)),flush=True)
