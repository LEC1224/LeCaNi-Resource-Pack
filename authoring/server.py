"""Server-specific cutouts, legacy UV migrations, paintings, language and CTM."""
import base64
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from materials import byte, rgb, rgba, lum, surface, X, Y
from sprites import raster, palette_scale

TEX="assets/minecraft/textures/"
CTM="assets/minecraft/optifine/ctm/glass/"
GLASS_NAMES={"aregular":"glass","ztinted":"tinted_glass","lightblue":"light_blue_stained_glass","silver":"light_gray_stained_glass"}
def glass_name(folder):return GLASS_NAMES.get(folder,folder+"_stained_glass")

# The eight connection bits, by standard 47-tile CTM index. Clockwise from west:
# W, SW, S, SE, E, NE, N, NW. Diagonals matter when both adjacent sides connect.
CTM_NEIGHBORS=(0,16,17,1,20,5,84,21,117,93,215,245,4,28,31,7,80,65,81,69,213,87,
               95,125,68,124,255,199,92,23,116,29,247,253,119,221,64,112,241,193,113,
               197,209,71,223,127,85)

def glass(im,neighbors=None):
    a=np.asarray(im.convert("RGBA"),np.int16)
    center=a[8,8];clear=center[3]==0
    coords=[(0,8),(15,8),(8,0),(8,15),(0,0),(0,15),(15,0),(15,15)]
    observed=[bool(abs(int(a[y,x,3]-center[3]))>12 or (a[y,x,3]>0 and np.max(np.abs(a[y,x,:3]-center[:3]))>16)) for y,x in coords]
    edges=observed
    if neighbors is not None:
        edges=[not (neighbors&bit) for bit in (64,4,1,16)]
        for side_a,side_b,diagonal in ((64,1,128),(64,16,32),(4,1,2),(4,16,8)):
            edges.append(bool(neighbors&side_a and neighbors&side_b and not neighbors&diagonal))
    masks=[Y<2,Y>61,X<2,X>61,(X<3)&(Y<3),(X>60)&(Y<3),(X<3)&(Y>60),(X>60)&(Y>60)]
    rim=np.zeros((64,64),bool)
    for yes,mask in zip(edges,masks):
        if yes:rim|=mask
    tint=np.array([189,218,221]) if clear else center[:3].astype(float)
    out=np.empty((64,64,4),np.uint8);out[:,:,:3]=byte(tint);out[:,:,3]=int(center[3])
    edgecolor=tint*.75+np.array([189,211,215])*.25 if not clear else tint
    highlight=((X+Y*.35)%21 < 3)*7+((Y==0)|(X==0))*5
    out[:,:,:3]=np.where(rim[:,:,None],byte(edgecolor+highlight[:,:,None]),out[:,:,:3])
    out[:,:,3]=np.where(rim,215 if clear else max(int(center[3])+50,170),out[:,:,3])
    out[out[:,:,3]==0]=0
    return Image.fromarray(out),''.join('1' if e else '0' for e in observed)

def print_painting(im,ref):
    # Keep road labels, route geometry, cutout signage and letterforms exactly recoverable.
    factor=max(1,round(max(ref.width*4/im.width,ref.height*4/im.height)))
    return im.resize((im.width*factor,im.height*factor),Image.Resampling.NEAREST) if factor>1 else im.copy()

def colosseum(source):
    raw=(source/(TEX+"painting/baroque.pdn")).read_bytes()
    head=re.search(rb'<pdnImage width="(\d+)" height="(\d+)"',raw)
    thumb=re.search(rb'<thumb png="([^"]+)"',raw)
    im=Image.open(io.BytesIO(base64.b64decode(thumb[1]))).convert("RGBA")
    assert im.size==(int(head[1]),int(head[2])),"The embedded flattened painting must be full resolution"
    return im

ARMOR={"diamond_layer_1":"humanoid/diamond","gold_layer_1":"humanoid/gold","iron_layer_1":"humanoid/iron","netherite_layer_1":"humanoid/netherite","netherite_layer_2":"humanoid_leggings/netherite"}
HUD={"hotbar":(0,0,182,22),"hotbar_selection":(0,22,24,46)}
BUTTONS={"button_disabled":(0,46,200,66),"button":(0,66,200,86),"button_highlighted":(0,86,200,106)}
PAINTINGS={"alban":"black modular sign glyph","aztec":"black modular sign glyph","aztec2":"black modular sign glyph","meditative":"black modular sign glyph","plant":"black modular sign glyph","back":"warmer wood on the back of the canvas","bomb":"server group scene","bust":"server landscape","donkey_kong":"labeled Nether transit and road map","endboss":"Deathaly on the throne","fighters":"black widescreen television","graham":"loudspeaker cabinet","kebab":"red and brown graphic","match":"desert settlement view","pointer":"LeCaNi logo over a world map","pool":"wide flat-panel display","skull_and_roses":"Carlatornet architectural photograph","stage":"nighttime server interior","sunset":"coastal landscape","void":"server town and landscape","wanderer":"Red Bull vending machine","wasteland":"desktop monitor with its stand","wither":"server city scene"}
ITEMS={"apple":"red apple with green leaves","birch_door":"modern pale door with one large window","bowl":"crushed blue empty drink can","bread":"yellow Marcusfras packet","cooked_beef":"hamburger with bun and filling","cooked_chicken":"three individual nuggets","cooked_porkchop":"hotdog in a bun","diamond_axe":"widened double-bitted diamond head","diamond_helmet":"shaped opening and extended cheek guards","diamond_hoe":"long turquoise blade and pommel","diamond_pickaxe":"additional inner prong","diamond_shovel":"slimmer faceted turquoise spade","diamond_sword":"large swept teal crossguard","emerald":"squat lime-green faceted gemstone","firework_rocket":"slim upright silver-and-blue Red Bull can","golden_helmet":"open gold crown","iron_axe":"double-bitted silver head","iron_helmet":"cheek guards and shaped face opening","iron_sword":"curved silver blade","mushroom_stew":"full blue LeCokeNi drink can","netherite_axe":"diamond core in a dark double-bitted head","netherite_hoe":"turquoise counterweight on the grip","netherite_pickaxe":"turquoise insert in the dark head","netherite_shovel":"turquoise ferrule and pommel","netherite_sword":"large turquoise guard on a dark blade","oak_door":"single broad clear window and dark handle","totem_of_undying":"smaller, lower-set inventory silhouette"}
BLOCKS={"cobblestone":"smaller, darker fieldstones","mossy_cobblestone":"dark fieldstones with green recessed joints","deepslate":"smoother continuous slate instead of a cobbled field","deepslate_top":"reduced contrast and less chunky fractures","gold_block":"smooth, saturated golden metal","diamond_block":"smooth saturated cyan gem block","redstone_block":"smooth saturated red face","iron_block":"smooth brushed silver face","daylight_detector_inverted_top":"dark blue solar cells","command_block":"control panel with colored status lights"}
def block_note(k):
    if k in ("cobblestone","mossy_cobblestone"):
        return "Small, irregular dressed stones laid in three staggered courses." + (" Green growth in the recessed joints." if k.startswith("mossy") else "")
    if k in BLOCKS:return BLOCKS[k]
    if "stained_glass" in k or k.startswith("glass"):return "clear glass with unobstructed center and thinner colored outlines"
    if k.startswith("deepslate_") and k.endswith("_ore"):return "ore deposits retained over the smoother server deepslate"
    if "sandstone" in k:return "deeper toasted sandstone value with the original cut or glyph identity"
    if k.startswith("birch_") or k.startswith("oak_door"):return "modern window opening with pale trim and dark hardware"
    if k.startswith("crafting_table"):return "revised workshop face, tool silhouettes and worktop pattern"
    return "server face palette and shape"

def wood_joinery(im,k):
    base=np.array(raster(im,"block","block/"+k+".png"))
    a=base[:,:,:3].astype(np.float32)
    grain=lum(surface("birch_planks" if "birch" in k else "hearth_oak_planks",False))
    grain=grain-grain.mean()
    wood=(a[:,:,0]>a[:,:,2]*1.12)&(a[:,:,1]>a[:,:,2]+5)
    a+=np.clip(grain,-25,25)[:,:,None]*wood[:,:,None]*.52
    return rgba(a,base[:,:,3])

def solar():
    row=np.floor(3*Y/64);col=np.floor(3*X/64)
    xx=(3*X)%64;yy=(3*Y)%64;frame=(xx<5)|(yy<5)
    shine=6*np.sin((X+Y)*.12)+4*((X%5)==0)+2*((Y%4)==0)
    base=np.array([39,47,89])+shine[:,:,None]+((row+col)%2)[:,:,None]*3
    base[frame]=[30,33,52]
    return rgba(base)

def special_block(k,im):
    if k=="glass" or k=="tinted_glass" or k.endswith("_stained_glass"):return glass(im)[0]
    if "glass_pane_top" in k:return palette_scale(im)
    if k=="daylight_detector_inverted_top":return solar()
    if k.startswith("crafting_table_"):return wood_joinery(im,k)
    if k in {"gold_block","iron_block","diamond_block","redstone_block"}:
        a=rgb(raster(im,"block","block/"+k+".png"));brush=np.sin((Y+X*.14)*2.7)*1.2
        return rgba(a+brush[:,:,None])
    return None

def write_languages(out):
    names={"en_us":{"firework_rocket":"Red Bull","firework_rocket.flight":"Caffeine Strength:","bread":"Marcusfras","cooked_beef":"Hamburger","cooked_chicken":"Chicken Nuggets","cooked_porkchop":"Hotdog","mushroom_stew":"LeCokeNi","bowl":"Can"},
           "sv_se":{"firework_rocket":"Red Bull","firework_rocket.flight":"Koffeinhalt:","bread":"Marcusfras","cooked_beef":"Hamburgare","cooked_chicken":"Kycklingnuggets","cooked_porkchop":"Varmkorv","mushroom_stew":"LäsCaNi","bowl":"Burk","rotten_flesh":"Cola"}}
    signs={"donkey_kong":("Nether Road Map","Nethervägkarta"),"baroque":("Colosseum Seating Guide","Colosseums läktarkarta"),"wanderer":("Red Bull Vending Machine","Red Bull-automat"),"graham":("Loudspeaker","Högtalare"),"skull_and_roses":("Carlatornet","Carlatornet"),"pointer":("LeCaNi","LeCaNi")}
    folder=out/"assets/minecraft/lang";folder.mkdir(parents=True,exist_ok=True)
    for i,(lang,entries) in enumerate(names.items()):
        data={"item.minecraft."+k:v for k,v in entries.items()}
        data.update({"painting.minecraft."+k+".title":v[i] for k,v in signs.items()})
        (folder/(lang+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")

def write_ctm(source,out):
    emitted={}
    for folder in sorted((source/CTM).iterdir()):
        if not folder.is_dir():continue
        block=glass_name(folder.name)
        dest=out/CTM/folder.name;dest.mkdir(parents=True,exist_ok=True)
        for i in range(47):
            src=folder/(str(i)+".png");im,signature=glass(Image.open(src),CTM_NEIGHBORS[i])
            destname=dest/(str(i)+".png");im.save(destname)
            emitted[src.relative_to(source).as_posix()]=(destname.relative_to(out).as_posix(),signature)
        for target in [block]+([] if block=="tinted_glass" else [block+"_pane"]):
            rule=["matchBlocks=minecraft:"+target,"method=ctm","tiles=0-46","connect=block"]
            if target.endswith("_pane"):
                rule.extend(["matchTiles=minecraft:block/lecani_glass/"+block+"_body","faces=sides"])
            (dest/(target+".properties")).write_text("\n".join(rule)+"\n",encoding="ascii")
    return emitted
