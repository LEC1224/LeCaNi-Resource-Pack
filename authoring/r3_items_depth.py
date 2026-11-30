"""Resolve vanilla stateful model leaves, preserving their original transforms and tint sources."""
import copy
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from held_tools import HAND_VIEWS, TIERS, TOOLS, rectangles

MODELS = "assets/minecraft/models/"
DEFS = "assets/minecraft/items/"
TEX = "assets/minecraft/textures/"
PREFIX = "minecraft:item/lecani_relief/"
APPROVED_TOOLS = {tier+"_"+tool for tier in TIERS for tool in TOOLS}

# World/model units across the broadest cross section. Delicate perimeters and tool
# tips use a fraction of these widths; a bowl and a pressed record have different sections.
PROFILES = {
    "spear": (.11, 1.05), "blade": (.13, .92), "brush": (.18, 1.65),
    "hammer": (.25, 3.8), "striker": (.16, 1.55), "bow": (.13, 1.15),
    "stock": (.14, 1.9), "rod": (.12, 1.10), "key": (.12,.92),
    "sphere": (.32, 6.4), "pebble": (.28, 2.85), "gem": (.20, 2.3),
    "ingot": (.35, 2.65), "vessel": (.28, 5.35), "bottle": (.20, 3.7),
    "plate": (.14, .47), "dial": (.24, 1.45), "loaf": (.23, 3.15),
    "fish": (.17, 1.75), "pouch": (.20, 2.55), "bound": (.22, 1.2),
    "carving": (.16, 1.7), "candle": (.20, 2.1), "horn": (.18, 2.75),
}
VOLUMES = {
    "mace":"hammer","shears":"blade","flint_and_steel":"striker","brush":"brush",
    "bow":"bow","crossbow":"stock","fishing_rod":"rod","carrot_on_a_stick":"rod",
    "warped_fungus_on_a_stick":"rod","goat_horn":"horn","spyglass":None,
    "shield":None,"trident":None,"trial_key":"key","ominous_trial_key":"key",
    "compass":"dial","recovery_compass":"dial","clock":"dial",
    "bowl":"vessel","mushroom_stew":"vessel","rabbit_stew":"vessel","suspicious_stew":"vessel",
    "beetroot_soup":"vessel","potion":"bottle","splash_potion":"bottle","lingering_potion":"bottle",
    "dragon_breath":"bottle","ender_pearl":"sphere","ender_eye":"sphere","heart_of_the_sea":"sphere",
    "slime_ball":"sphere","snowball":"sphere","clay_ball":"pebble","magma_cream":"sphere",
    "fire_charge":"sphere","wind_charge":"sphere","golden_apple":"sphere","enchanted_golden_apple":"sphere",
    "apple":"sphere","chorus_fruit":"sphere","popped_chorus_fruit":"sphere","potato":"pebble",
    "baked_potato":"pebble","poisonous_potato":"pebble","beetroot":"pebble","carrot":"loaf",
    "golden_carrot":"loaf","bread":"loaf","cooked_beef":"loaf","cooked_chicken":"loaf","cooked_porkchop":"loaf",
    "porkchop":"loaf","beef":"loaf","mutton":"loaf","chicken":"loaf","rabbit":"loaf",
    "cooked_mutton":"loaf","cooked_rabbit":"loaf","pumpkin_pie":"loaf","cookie":"plate","honeycomb":"loaf",
    "melon_slice":"loaf","glistering_melon_slice":"loaf","diamond":"gem","emerald":"gem","quartz":"gem",
    "lapis_lazuli":"gem","prismarine_crystals":"gem","flint":"gem","coal":"pebble","charcoal":"pebble",
    "ghast_tear":"gem","resin_clump":"pebble","bone":"rod","stick":"rod","blaze_rod":"rod","breeze_rod":"rod",
    "totem_of_undying":"carving","firework_rocket":"bottle","nautilus_shell":"horn","shulker_shell":"horn",
    "turtle_scute":"carving","armadillo_scute":"carving","netherite_scrap":"gem","heavy_core":None,
    "book":"bound","enchanted_book":"bound","writable_book":"bound","written_book":"bound","knowledge_book":"bound",
    "cod":"fish","salmon":"fish","pufferfish":"sphere","tropical_fish":"fish","cooked_cod":"fish","cooked_salmon":"fish",
    "sweet_berries":"pebble","glow_berries":"pebble","egg":"sphere","candle":"candle","bucket":"vessel","bundle":"pouch",
    "lead":"rod","leather":"pouch","saddle":"pouch","name_tag":"plate","brick":"ingot","nether_brick":"ingot","resin_brick":"ingot",
    "nether_star":"gem","echo_shard":"gem","amethyst_shard":"gem","prismarine_shard":"gem",
    "ink_sac":"pouch","glow_ink_sac":"pouch","cocoa_beans":"pebble","spider_eye":"sphere","fermented_spider_eye":"sphere",
}


def profile(name):
    if name in VOLUMES:
        return VOLUMES[name]
    for suffix, shape in (("_spear","spear"),("_bucket","vessel"),("_ingot","ingot"),("_nugget","pebble"),
                          ("_bottle","bottle"),("_egg","sphere"),("_candle","candle"),("_bundle","pouch"),
                          ("_pottery_sherd","plate")):
        if name.endswith(suffix):
            return shape
    if name in ("raw_gold", "raw_iron", "raw_copper"):
        return "pebble"
    if name.startswith("music_disc_"):
        return "plate"
    return None


def rid_path(rid):
    return MODELS + rid.split(":")[-1] + ".json"


def canonical(rid):
    return rid if ":" in rid else "minecraft:"+rid


def walk_model(node):
    if isinstance(node, dict):
        if node.get("type") == "minecraft:model" and isinstance(node.get("model"),str):
            yield node
        else:
            for child in node.values():
                yield from walk_model(child)
    elif isinstance(node,list):
        for child in node:
            yield from walk_model(child)


def model_layers(van, model):
    layers, display = {}, {}
    chain = []
    while model.split(":")[-1] != "builtin/generated":
        path=rid_path(model)
        if path not in van.names or path in chain:
            return None
        chain.append(path)
        doc=van.obj(path)
        if "elements" in doc or "parent" not in doc:
            return None
        layers={**doc.get("textures",{}),**layers}
        display={**doc.get("display",{}),**display}
        model=doc["parent"]
    sprites=[]
    for i in range(5):
        slot="layer"+str(i)
        if slot not in layers:
            break
        texture=layers[slot]
        while texture.startswith("#"):
            texture=layers[texture[1:]]
        sprites.append(canonical(texture))
    return (sprites, display) if sprites else None


def sections(images, shape):
    masks=[np.asarray(im.convert("RGBA"))[:,:,3] >= 128 for im in images]
    # Generated layer order is significant: a tinted liquid sits beneath the clear glass.
    slots=np.zeros(masks[0].shape, dtype=np.uint8)
    for i,mask in enumerate(masks,1):
        slots[mask]=i
    mask=slots>0
    h,w=mask.shape
    distance=cv2.distanceTransform(np.pad(mask.astype("uint8"),1),cv2.DIST_L2,5)[1:-1,1:-1]
    dist=distance*64/min(h,w)
    yy,xx=np.indices(mask.shape,dtype=np.float32)
    x=(xx+.5)*64/w
    y=(yy+.5)*64/h
    if shape in ("sphere","vessel","bottle","pebble","pouch","loaf","fish","horn","candle"):
        normal=np.sqrt(np.clip((dist-.65)/max(5.,np.percentile(dist[mask],98)),0,1))
        # Necks, fish tails, twiggy leaves and bottle handles stay naturally narrow.
    elif shape in ("spear","rod","bow","stock","blade","brush","hammer","striker","key"):
        normal=np.clip((dist-.48)/4.6,0,1)
        if shape=="spear":
            # In-hand spear is a 32px projection, metal head in upper-left corner.
            normal *= np.where((x+y)<28,.58,1.)
        elif shape=="blade":
            normal *= np.where((x-y)>4,.58,1.)
        elif shape=="hammer":
            normal *= np.where((x+64-y)<75,.38,1.)
        elif shape=="stock":
            normal *= np.where(abs(x-y)<11,1.,.62)
    elif shape=="dial":
        normal=np.clip((dist-.65)/5.2,0,1)
    elif shape=="ingot":
        normal=np.clip((dist-.4)/6.,0,1)
    else:
        normal=np.clip((dist-.5)/max(3.5,np.percentile(dist[mask],88)),0,1)
    if shape in ("spear","rod","bow","stock","key","plate","blade"):
        bands=2*np.rint(normal*2)
    else:
        bands=np.rint(normal*4)
    levels=np.where(mask,1+bands.astype(np.uint8),0)
    return levels,slots


def cuboids(levels, slots, shape):
    lo,hi=PROFILES[shape]
    h,w=levels.shape
    # Include the material slot in the run key, so a glass outline can remain untinted
    # right against a component-colored liquid without changing the inventory artwork.
    tags=np.where(levels>0,slots*8+levels,0)
    padded=np.pad(levels,1)
    data=[]
    rows=list(rectangles(tags))
    columns=[(y,x,bottom,right,tag) for x,y,right,bottom,tag in rectangles(tags.T)]
    for x,y,right,bottom,tag in min((rows,columns),key=len):
        slot,level=divmod(tag,8)
        u,v,u1,v1=x*16/w,y*16/h,right*16/w,bottom*16/h
        z=(lo+(hi-lo)*(level-1)/4)/2
        uv={"south":[u,v,u1,v1],"north":[u1,v,u,v1]}
        edges=[
            ("west",padded[y+1:bottom+1,x],[u+8/w,v,u+8/w,v1]),
            ("east",padded[y+1:bottom+1,right+1],[u1-8/w,v,u1-8/w,v1]),
            ("up",padded[y,x+1:right+1],[u,v+8/h,u1,v+8/h]),
            ("down",padded[bottom+1,x+1:right+1],[u,v1-8/h,u1,v1-8/h]),
        ]
        for face,adj,strip in edges:
            if np.any(adj<level):
                uv[face]=strip
        faces={f:{"uv":coords,"texture":"#layer"+str(slot-1),"tintindex":slot-1} for f,coords in uv.items()}
        data.append({"from":[u,16-v1,round(8-z,4)],"to":[u1,16-v,round(8+z,4)],"faces":faces})
    return data


def write_model(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    if "elements" in obj:
        head={k:v for k,v in obj.items() if k!="elements"}
        top=json.dumps(head,indent=2)[:-2]
        els=",\n    ".join(json.dumps(el,separators=(",",":")) for el in obj["elements"])
        data=top+',\n  "elements": [\n    '+els+'\n  ]\n}\n'
    else:
        data=json.dumps(obj,indent=2)+"\n"
    # Same inputs give byte-identical resources on Windows or Unix.
    path.write_bytes(data.encode("utf-8"))


def original_leaf(rid):
    return "minecraft:item/" + rid.split(PREFIX,1)[1]


def make_depth(out, van, definitions):
    geometries, leaves, authored = {}, {}, {}
    for path in definitions:
        name=Path(path).stem
        shape=profile(name)
        if shape is None or name in APPROVED_TOOLS:
            continue
        vanilla=van.obj(path)
        item=copy.deepcopy(vanilla)
        changed=set()
        for node in walk_model(item["model"]):
            original=canonical(node["model"])
            if original in leaves:
                node["model"]=leaves[original]
                changed.add(original)
                continue
            if not original.startswith("minecraft:item/"):
                continue
            short=original[len("minecraft:item/"):]
            # Spears' inventory sprite and all native display-context branches stay faithful.
            if shape=="spear" and not short.endswith("_in_hand"):
                continue
            bindings=model_layers(van,original)
            if not bindings:
                continue
            textures,display=bindings
            paths=[out/(TEX+t.split(":")[-1]+".png") for t in textures]
            if not all(p.is_file() for p in paths):
                continue
            images=[]
            for p in paths:
                with Image.open(p) as im:
                    images.append(im.convert("RGBA"))
            if any(im.width!=im.height or im.size!=images[0].size for im in images):
                continue
            levels,slots=sections(images,shape)
            key=(shape,levels.shape,hashlib.sha256(levels.tobytes()+slots.tobytes()).digest())
            if key not in geometries:
                geometry=PREFIX+"geometry/"+short
                write_model(out/rid_path(geometry),{"ambientocclusion":False,"elements":cuboids(levels,slots,shape)})
                geometries[key]=geometry
            rid=PREFIX+short
            leaf={"parent":geometries[key],"textures":{"particle":textures[0],**{"layer"+str(i):t for i,t in enumerate(textures)}},"display":display}
            write_model(out/rid_path(rid),leaf)
            leaves[original]=rid
            node["model"]=rid
            changed.add(original)
        if changed:
            item["model"]={"type":"minecraft:select","property":"minecraft:display_context",
                           "cases":[{"when":list(HAND_VIEWS),"model":item["model"]}],"fallback":vanilla["model"]}
            write_model(out/path,item)
            authored[path]=(shape,len(changed))
    current={out/rid_path(rid) for rid in list(geometries.values())+list(leaves.values())}
    directory=out/(MODELS+"item/lecani_relief")
    for old in directory.rglob("*.json"):
        old.resolve().relative_to(directory.resolve())
        if old not in current and not old.is_symlink():
            old.unlink()
    return authored, len(leaves), len(geometries)
