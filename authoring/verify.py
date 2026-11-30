"""Independent archive, animation, palette, adjacency, bond and source-preservation checks."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from build import Vanilla
from held_tools import HAND_VIEWS, TIERS, TOOLS, MODEL_DIR
from masonry import STONE, SLATE
from panes import PANES
from materials import WOODS
from timber import OAK_WEIGHTS, WEIGHTS, hearthland_oak
from r3_special import verify_special
from r3_blocks import verify_blocks
from r3_items import verify_items
from r3_ui_review import verify_ui
from r3_registry import verify_registry
from joinery import SPECIES
from server import TEX,CTM,PAINTINGS,CTM_NEIGHBORS
from sprites import animation_grid

def verify_held(z, van):
    count = 0
    for tier in TIERS:
        for tool in TOOLS:
            name = tier + "_" + tool
            item = "assets/minecraft/items/"+name+".json"
            select = json.loads(z.read(item))["model"]
            assert select["fallback"] == van.obj(item)["model"]
            case = select["cases"][0]
            assert set(case["when"]) == set(HAND_VIEWS)
            assert case["model"]["model"] == "minecraft:item/lecani_held/"+name
            geo = json.loads(z.read(MODEL_DIR+"/"+name+".json"))
            assert geo["display"] == van.obj("assets/minecraft/models/item/handheld.json")["display"]
            image = Image.open(io.BytesIO(z.read(TEX+"item/"+name+".png"))).convert("RGBA")
            mask = np.asarray(image)[:, :, 3] >= 128
            depth = np.zeros(mask.shape)
            for part in geo["elements"]:
                x, low, front = part["from"]; right, high, back = part["to"]
                u, v, u1, v1 = part["faces"]["south"]["uv"]
                assert [u,v,u1,v1] == [x,16-high,right,16-low] and abs(front+back-16)<.001
                assert part["faces"]["north"]["uv"] == [u1,v,u,v1]
                area = depth[round(4*v):round(4*v1),round(4*u):round(4*u1)]
                assert not area.any()
                area[:] = back-front
            assert np.array_equal(mask,depth>0) and len(np.unique(depth[mask]))>=4,name
            assert depth[mask].min()<.20 and .64<=depth.max()<1,name
            count += 1
    return count

def validate(bundle,source,van):
    root=Path(__file__).resolve().parent.parent
    cov=list(csv.DictReader((root/"authoring/vanilla-coverage.csv").open(encoding="utf8")))
    audit=list(csv.DictReader((root/"authoring/server-texture-audit.csv").open(encoding="utf-8-sig")))
    layers=list(csv.DictReader((root/"authoring/layered-source-audit.csv").open(encoding="utf-8-sig")))
    input_names={p.relative_to(source).as_posix() for p in (source/"assets").rglob("*.png")}|{"pack.png"}
    assert {row["source"] for row in audit}==input_names and len(audit)==len(input_names)
    assert {r["source"] for r in layers}=={p.relative_to(source).as_posix() for p in (source/"assets").rglob("*.pdn")}
    for r in audit:
        assert hashlib.sha256((source/r["source"]).read_bytes()).hexdigest()==r["source_sha256"]
        assert r["interpretation"] and r["draft_treatment"] and r["vanilla_reference"] in van.names
    assert {r["resource"] for r in cov}=={n for n in van.names if n.startswith(TEX) and n.endswith(".png")}
    repainted=sum(r["method"]=="source color regions painted with native material studies" for r in cov)
    with zipfile.ZipFile(bundle) as z:
        paths=set(z.namelist()); assert len(paths)==len(z.namelist()) and z.testzip() is None
        tree={p.relative_to(root).as_posix() for p in (root/"assets").rglob("*") if p.is_file()}|{"pack.png","pack.mcmeta"}
        assert paths==tree
        for path in paths:
            data=z.read(path);assert data==(root/path).read_bytes()
            assert re.fullmatch("[a-z0-9_./-]+",path)
            if path.endswith((".json",".mcmeta")):json.loads(data)
            if path.endswith(".png"):
                with Image.open(io.BytesIO(data)) as im:im.verify()
        settings=json.loads(z.read("pack.mcmeta"))["pack"]
        assert settings["min_format"]==settings["max_format"]==[75,0]
        def im(p):return Image.open(io.BytesIO(z.read(p))).convert("RGBA")
        def tile(name):return np.array(im(TEX+"block/"+name+".png"))
        held=verify_held(z,van)
        for wood in SPECIES:
            top=tile(wood+"_door_top");bottom=tile(wood+"_door_bottom")
            assert top.shape==bottom.shape==(64,64,4)
            assert tile(wood+"_trapdoor").shape==(64,64,4)
            if wood in ("oak","birch"):
                whole=np.vstack([top,bottom])
                end=83 if wood=="birch" else 42
                assert whole[17:end,18:46,3].max()==0 and whole[108,32,3]==255
                trim=whole[8:52,:12,:3].astype(int)
                assert not ((trim[:,:,2]>trim[:,:,0]+25)&(trim[:,:,1]>trim[:,:,0]+25)).any()
        frames=0;paletted=0
        for r in cov:
            n=r["resource"];ref=van.image(n)
            if r["draft_size"]=="inherited":
                assert n not in paths;continue
            out=im(n)
            if not(n.startswith(TEX+"painting/") or n==TEX+"misc/pumpkinblur.png"):
                assert out.size==(ref.width*4,ref.height*4),(n,out.size,ref.size)
            if n+".mcmeta" in van.names:
                before=van.obj(n+".mcmeta");after=json.loads(z.read(n+".mcmeta"))
                if "animation" in before:
                    a,b=animation_grid(ref,before),animation_grid(out,after);assert len(a)==len(b)
                    assert [(v[0]*4,v[1]*4,v[2]*4,v[3]*4) for v in a]==b,n
                    assert before["animation"].get("frames")==after["animation"].get("frames")
                    frames+=1
                if "gui" in before:assert before["gui"]==after["gui"]
            if n in van.templates:
                a=np.array(ref);b=np.array(out)
                original=set(map(tuple,a[a[:,:,3]>0][:,:3]));derived=set(map(tuple,b[b[:,:,3]>0][:,:3]));assert derived<=original,n
                paletted+=1
        for cat,expected in (("block",1111),("item",792),("entity",615),("painting",52)):
            initial={n for n in van.names if n.startswith(TEX+cat+"/") and n.endswith(".png")}
            assert len(initial)==expected and initial<=paths
        for name in PAINTINGS:
            n=TEX+"painting/"+name+".png";art=Image.open(source/n).convert("RGBA");actual=im(n)
            assert actual.width%art.width==0 and actual.height%art.height==0
            assert np.array_equal(actual,art.resize(actual.size,Image.Resampling.NEAREST)),name
        for loc in ["en_us","sv_se"]:
            lang=json.loads(z.read("assets/minecraft/lang/"+loc+".json"))
            assert lang["item.minecraft.firework_rocket"]=="Red Bull" and lang["item.minecraft.bread"]=="Marcusfras"
        checked_ctm=0
        for rule in sorted(n for n in paths if n.endswith(".properties")):
            data=dict(line.split("=",1) for line in z.read(rule).decode().splitlines() if "=" in line)
            assert data["tiles"]=="0-46" and data["method"]=="ctm"
            for j in range(47):assert str(Path(rule).parent/str(j)).replace("\\","/")+".png" in paths
        for r in audit:
            if not (r["source"].startswith(CTM) and r["draft_resource"]):continue
            src=np.array(Image.open(source/r["source"]).convert("RGBA"))
            dest=np.array(im(r["draft_resource"]))
            def sig(a):
                end=len(a)-1;mid=len(a)//2;c=a[mid,mid,:].astype(int)
                return [abs(int(a[y,x,3])-c[3])>12 or (a[y,x,3]>0 and np.max(abs(a[y,x,:3].astype(int)-c[:3]))>16) for y,x in ((0,mid),(end,mid),(mid,0),(mid,end),(0,0),(0,end),(end,0),(end,end))]
            mask=CTM_NEIGHBORS[int(Path(r["source"]).stem)]
            sides=[not(mask&bit) for bit in (64,4,1,16)]
            corners=[sides[v] or sides[h] or not(mask&diag) for v,h,diag in ((0,2,128),(0,3,32),(1,2,2),(1,3,8))]
            assert sig(dest)==sides+corners,r["source"]
            for y,x,v,h,diag in ((2,2,0,2,128),(2,61,0,3,32),(61,2,1,2,2),(61,61,1,3,8)):
                dot=not np.array_equal(dest[y,x],dest[32,32])
                assert dot==(not sides[v] and not sides[h] and not(mask&diag)),r["source"]
            if mask==255:
                assert np.all(dest==dest[32,32]),r["source"]
            assert src[8,8,3]==dest[32,32,3];checked_ctm+=1
        assert checked_ctm==846
        groups={}
        for n in paths:
            if n.startswith(TEX+"block/lecani_variants/") and n.endswith("_1.png"):
                name=n.rsplit("/",1)[1][:-6]
                groups[name]=[tile(name)]+[tile("lecani_variants/"+name+"_"+str(i)) for i in [1,2,3]]
        assert len(groups)>=38
        paircount=0;worst=0
        for key,alts in groups.items():
            assert len({a.tobytes() for a in alts})==4,key
            if key in STONE|SLATE:continue
            for a in alts:
                for b in alts:
                    for right,left in [(a[:,-1,:],b[:,0,:]),(a[-1,:,:],b[0,:,:])]:
                        diff=int(np.abs(right.astype(int)-left.astype(int)).max());worst=max(worst,diff);assert diff<=1,(key,diff)
                        paircount+=1
        for ore in ["coal","iron","copper","gold","diamond","emerald","redstone","lapis"]:
            for prefix,host in [("","stone"),("deepslate_","deepslate")]:
                a=tile(prefix+ore+"_ore");b=tile(host)
                assert np.array_equal(a[[0,-1]],b[[0,-1]]) and np.array_equal(a[:,[0,-1]],b[:,[0,-1]]),ore
        for face,rows,w in [("stone_bricks",2,64),("deepslate_bricks",2,64),("deepslate_tiles",8,16)]:
            a=tile(face)[:,:,:3].mean(2);h=64//rows
            for y in range(0,64,h):
                assert a[y].mean()+5<a[y+2].mean(),(face,y)
                middle=a[y+3:y+h-2].mean(0)
                # Every full stone has the expected length along the running bond.
                if face=="deepslate_tiles":
                    for x in range((-(y//h%2)*(w//2)-w//5)%w,64,w):
                        assert middle[x]<np.percentile(middle,30),(face,x)
        for name in ("cobblestone","mossy_cobblestone"):
            a=tile(name)[:,:,:3].mean(2)
            for row in (0,20,43):
                assert np.median(a.take(range(row-1,row+2),axis=0,mode="wrap").min(0)) < np.median(a[(row+8)%64])-8
        gray=tile("stone")[:,:,:3].astype(float).mean((0,1))
        sand=tile("sandstone")[:,:,:3].astype(float).mean((0,1))
        assert np.ptp(gray)<3 and sand[0]-sand[2]>35
        models=[n for n in paths if n.startswith("assets/minecraft/blockstates/")]
        def resolve(rid,folder):
            return "assets/minecraft/"+folder+"/"+rid.split(":")[-1]+".json"
        for n in models:
            state=json.loads(z.read(n))
            options=list(state.get("variants",{}).values())+[p["apply"] for p in state.get("multipart",[])]
            for opts in options:
                for opt in opts if isinstance(opts,list) else [opts]:
                    modelkey=resolve(opt["model"],"models");assert modelkey in paths|van.names
                    model=json.loads(z.read(modelkey)) if modelkey in paths else van.obj(modelkey)
                    for k,v in model.get("textures",{}).items():
                        if not v.startswith("#"):assert TEX+v.split(":")[-1]+".png" in paths|van.names
        for block in PANES:
            name=block+"_pane"; key="assets/minecraft/blockstates/"+name+".json"
            before=van.obj(key)["multipart"]; actual=json.loads(z.read(key))["multipart"]
            assert actual[:len(before)]==before and len(actual)==len(before)+4
            for rule in actual[len(before):]:
                assert [v["weight"] for v in rule["apply"]]==[9,2,1]
            tint=tile("lecani_glass/"+block+"_body")
            assert len(np.unique(tint.reshape(-1,4),axis=0))==1
            rim=tile(name+"_top")
            assert rim[:,28:36,3].min()>0 and rim[:,:28,3].max()==rim[:,36:,3].max()==0
        for i in (1,2):
            a=tile("lecani_glass/glint_"+str(i))
            assert 10<np.count_nonzero(a[:,:,3])<64 and a[:,:,3].max()>=128
            for part in ("side","side_alt"):
                model=json.loads(z.read("assets/minecraft/models/block/lecani_glass/glint_"+part+str(i)+".json"))
                assert model["textures"]["glint"]=="minecraft:block/lecani_glass/glint_"+str(i)
                assert all(face["texture"]=="#glint" for e in model["elements"] for face in e["faces"].values())
        for name in ("piston_side","observer_top","chiseled_bookshelf_side","lectern_sides","stonecutter_side"):
            a=tile(name)[:,:,:3].astype(float)
            for axis in (0,1):
                gradients=np.abs(np.diff(a,axis=axis)).mean(2)
                if axis==1:gradients=gradients.T
                # Four-texel seams expose the old 16px lattice on a 64px block.
                assert gradients[3::4].mean()<1.45*gradients.mean(),name
        for wood in WOODS:
            name=wood+"_planks"
            variants=json.loads(z.read("assets/minecraft/blockstates/"+name+".json"))["variants"][""]
            assert [v["weight"] for v in variants]==list(OAK_WEIGHTS if wood=="oak" else WEIGHTS)
            boards=[tile(name)]+[tile("lecani_timber/"+name+"_"+str(i)) for i in range(1,len(WEIGHTS))]
            assert len({b.tobytes() for b in boards})==len(boards)
            for b in boards:
                assert np.array_equal(b[:,0],boards[0][:,-1])
            if wood=="oak":
                reference=np.asarray(Image.open(root/"authoring/masters/joinery/hearthland-oak.png")).mean((0,1))
                for i,b in enumerate(boards):
                    quiet=np.asarray(hearthland_oak(i,False))
                    change=np.any(b!=quiet,axis=2)
                    assert change.sum()==(5 if i in (6,7) else 0)
                    assert np.max(abs(b[:,:,:3].mean((0,1))-reference))<1
                assert sum(OAK_WEIGHTS[6:])/sum(OAK_WEIGHTS)==1/32
        for name in ("oak_stairs","oak_slab","oak_fence","oak_fence_gate","oak_log","deepslate_brick_wall"):
            p="assets/minecraft/blockstates/"+name+".json"
            old=van.obj(p);new=json.loads(z.read(p))
            if "multipart" in old:
                assert [v.get("when") for v in old["multipart"]]==[v.get("when") for v in new["multipart"]]
                original=[v["apply"] for v in old["multipart"]];after=[v["apply"] for v in new["multipart"]]
            else:
                assert old["variants"].keys()==new["variants"].keys()
                original=list(old["variants"].values());after=list(new["variants"].values())
            for before,choices in zip(original,after):
                base=before if isinstance(before,dict) else before[0]
                assert choices[0]["model"]==base["model"]
                assert all(all(v.get(k)==base.get(k) for k in ("x","y","uvlock")) for v in choices)
    print(json.dumps(dict(oak_pin_knot_probability="1/32",oak_pin_knot_footprint=[3,3],
        registry=verify_registry(root,van),blocks=verify_blocks(root,van),items=verify_items(root,van),
        interface=verify_ui(root,van,source),special_renderers=verify_special(root,van),source_pngs=len(audit),layered_sources=len(layers),vanilla_textures=len(cov),ctm_states=checked_ctm,
        animation_sheets=frames,held_tool_models=held,connected_pane_colors=len(PANES),door_and_trapdoor_sets=len(SPECIES),plank_variants_per_species=len(WEIGHTS),secondary_block_faces_repainted=repainted,palette_templates=paletted,custom_blockstates=len(models),ordered_natural_edge_pairs=paircount,max_edge_channel_delta=worst,
        full_stone_brick_texels=[64,32],deepslate_brick_texels=[64,32],cobblestone_courses=3,deepslate_tile_texels=[16,8],zip_bytes=bundle.stat().st_size,sha1=hashlib.sha1(bundle.read_bytes()).hexdigest()),indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("bundle",type=Path);ap.add_argument("server",type=Path);ap.add_argument("jar",type=Path);ap.add_argument("asset_root",type=Path);a=ap.parse_args();validate(a.bundle,a.server,Vanilla(a.jar,a.asset_root))
