"""Per-file server comparison, including optional connectivity masks and retired assets."""
import base64
import csv
import hashlib
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image

from server import TEX,CTM,ARMOR,ITEMS,PAINTINGS,block_note,glass_name

def fingerprint(raw):return hashlib.sha256(raw).hexdigest()
def tag(im):return "{}x{}".format(*im.size)
def difference(a,b):
    aa=np.array(a.convert("RGBA").resize((64,64),Image.Resampling.NEAREST))
    bb=np.array(b.convert("RGBA").resize((64,64),Image.Resampling.NEAREST))
    aa[aa[:,:,3]==0]=0;bb[bb[:,:,3]==0]=0
    return round(float(np.any(aa!=bb,axis=2).mean()*100),2)

def audit(source,van,out,routes):
    rows=[]
    for f in sorted(list((source/"assets").rglob("*.png"))+[source/"pack.png"]):
        rel=f.relative_to(source).as_posix();k=f.stem;raw=f.read_bytes()
        im=Image.open(io.BytesIO(raw)).convert("RGBA")
        dest=rel;counter=rel;kind="same resource ID";note="";treatment=""
        if rel in routes:
            dest,sig=routes[rel];counter=TEX+"block/"+glass_name(f.parent.name)+".png"
            kind="CTM state versus corresponding vanilla glass"
            note="Neighbour-specific outer edges and corner returns. Mask "+sig+" (top, bottom, left, right, TL, TR, BL, BR)."
            treatment="Rebuilt from the CTM neighbor layout. Corners return only at a missing diagonal between two joined sides."
            if f.stem=="26":
                treatment="Fully surrounded glass uses the interior tint across the full tile. Occasional pane glints are selected independently."
        elif rel.startswith(CTM):
            mat=glass_name(f.parent.name);counter=TEX+"block/"+mat+".png"
            kind="CTM helper versus material";dest=""
            note="Unreferenced editor sheet, pack graphic, alternate or extra tile. The active CTM range is 0 through 46."
            treatment="Audited as source material. The active appearance is implemented by the numbered CTM tiles."
        elif rel=="pack.png":
            note="Server pack icon";treatment="Server identity retained on the immersive pack icon."
        elif rel.startswith(TEX+"models/armor/"):
            counter=TEX+"entity/equipment/"+ARMOR[k]+".png";dest=counter;kind="legacy equipment UV to current ID"
            note="Server equipment UV artwork, including altered helmet profile or netherite fittings."
            treatment="Reconstructed inside the same UV islands at fourfold texel density."
        elif rel==TEX+"item/sign.png":
            counter=dest=TEX+"item/oak_sign.png";kind="renamed inventory ID";note="Older plain oak sign item.";treatment="Ported the server artwork to the oak sign slot."
        elif rel==TEX+"block/command_block.png":
            counter=dest=TEX+"block/command_block_front.png";kind="legacy single face to animated front";note="Colored status indicator panel.";treatment="Rebuilt the console in each modern front animation frame."
        elif rel==TEX+"gui/widgets.png":
            counter=TEX+"gui/sprites/hud/hotbar.png";dest=counter;kind="legacy atlas to split HUD and button sprites"
            note="Cleaner server hotbar, slot selection and button treatments."
            treatment="Compared the hotbar UV rectangle, ported the hotbar, selected slot and three menu-button states."
        elif rel==TEX+".particle/particles.png":
            counter=TEX+"particle/generic_0.png";dest="";kind="historical disabled particle atlas"
            note="The dot-prefixed legacy folder does not bind a vanilla effect. Compared with the modern generic particle family."
            treatment="Current named particle sprites are reconstructed individually using their live frame definitions."
        elif rel.startswith(TEX+"painting/") and rel not in van.names:
            kind="reference sheet or historical atlas"
            if k.startswith("Colosseum"):
                counter=TEX+"painting/baroque.png";dest=counter;note="Two-panel seating chart reference.";treatment="The full-resolution 256px authored baroque.pdn composite supplies the live painting."
            elif k.startswith("Roads"):
                counter=TEX+"painting/donkey_kong.png";dest=counter;note="Road-map label reference.";treatment="The authored 1024x768 final road map supplies the live painting."
            else:
                counter=TEX+"painting/kebab.png";dest="";note="Historic multi-motif authoring atlas.";treatment="Its arrangement is superseded by individually compared live painting IDs."
        elif rel.startswith(TEX+"block/") and rel not in van.names:
            root="mossy_cobblestone" if "mossy" in k else "cobblestone" if "cobble" in k else "green_stained_glass" if "green" in k else "glass"
            counter=TEX+"block/"+root+".png";dest="";kind="unbound alternate versus corresponding block";note="Archived alternate or template for "+root+".";treatment="The active server skin at its correct resource ID supplies the draft."
        elif rel.startswith(TEX+"painting/"):
            note=PAINTINGS.get(k,"Original painting composition.")
            treatment="Preserved the composed server pixels and transparency at an integer scale." if k in PAINTINGS else "Pigment and contour reconstruction of the vanilla motif."
        elif rel.startswith(TEX+"block/"):
            note=block_note(k);treatment="Material-specific native 64px face, retaining the override's identity and transparency."
        elif rel.startswith(TEX+"item/"):
            note=ITEMS[k];treatment="New illustration matched to the source sprite's occupied inventory bounds."
            if k in ("oak_door","birch_door"):treatment="Inventory icon rendered from the same newly drawn 64 by 128 door used in the world."
        elif rel==TEX+"misc/pumpkinblur.png":
            note="Open central view with a soft dark perimeter.";treatment="Preserved the authored overlay and alpha falloff."
        else:raise ValueError("Unclassified server PNG: "+rel)
        comparison=van.read(counter);ref=Image.open(io.BytesIO(comparison)).convert("RGBA")
        if rel==TEX+"gui/widgets.png":compim=im.crop((0,0,182,22))
        else:compim=im
        pct=difference(compim,ref)
        item={"source":rel,"source_size":tag(im),"source_sha256":fingerprint(raw),"comparison_type":kind,"vanilla_reference":counter,"vanilla_size":tag(ref),"vanilla_sha256":fingerprint(comparison),"changed_pixels_at_64_percent":pct,"interpretation":note,"draft_treatment":treatment,"draft_resource":dest}
        historical={"gui/widgets.png":"gui/widgets.png",".particle/particles.png":"particle/particles.png","painting/paintings_kristoffer_zetterstrand.png":"painting/paintings_kristoffer_zetterstrand.png"}.get(rel[len(TEX):])
        item["historical_reference"]="";item["historical_comparison_percent"]=""
        if historical:
            old=source.parent/"1.9 Assets/minecraft/textures"/historical
            if old.is_file():
                item["historical_reference"]="Java 1.9 / "+historical
                item["historical_comparison_percent"]=difference(im,Image.open(old))
        if dest:
            assert (out/dest).is_file(),dest
            with Image.open(out/dest) as result:item["draft_size"]=tag(result)
        else:item["draft_size"]=""
        rows.append(item)
    with (out/"authoring/server-texture-audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    return rows

def layered_sources(source,van,out):
    rows=[]
    for f in sorted((source/"assets").rglob("*.pdn")):
        rel=f.relative_to(source).as_posix();raw=f.read_bytes()
        head=re.search(rb'<pdnImage width="(\d+)" height="(\d+)" layers="(\d+)"',raw)
        thumb=Image.open(io.BytesIO(base64.b64decode(re.search(rb'<thumb png="([^"]+)"',raw)[1]))).convert("RGBA")
        key=rel[:-4]+".png"
        if "Colosseum map" in rel:key=TEX+"painting/baroque.png"
        ref=van.image(key)
        rows.append((rel,head[1].decode()+"x"+head[2].decode(),int(head[3]),tag(thumb),key,tag(ref),difference(thumb,ref),
                     "Recovered final artwork at original canvas size" if f.stem=="baroque" else "Component or alternate of the Colosseum guide" if "Colosseum" in rel else "Layered source for the active exported server artwork",fingerprint(raw)))
    with (out/"authoring/layered-source-audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["source","canvas","layers","embedded_preview","game_counterpart","vanilla_size","preview_diff_percent","treatment","source_sha256"]);w.writerows(rows)
