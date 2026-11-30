"""Build mixed field/architecture variants and trace the client blockstate/model graph."""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from materials import byte, close_edges, rgb
from r3_blocks_surfaces import (BONDS, CORALS, CROP, DYED, GRASSES, ORESHOST, RAW, brickwork,
                                decorated, decoration, mix_rim, ore, plant, rotational_rim,
                                textile, whole_clasts)


ASSETS = "assets/minecraft/"
TEXTURES = ASSETS+"textures/block/"
MODELS = ASSETS+"models/"
STATES = ASSETS+"blockstates/"
R3 = "block/lecani_r3/"
WEIGHTS = (4,3,2,1)
HOST_FACES = {"stone","deepslate","deepslate_top","netherrack"}


def image_path(out,name,index=0):
    part = "lecani_r3/"+name+"_"+str(index) if index else name
    return out/(TEXTURES+part+".png")


def png_path(out, name):
    return out/(TEXTURES+name+".png")


def host_name(name,index):
    return "lecani_variants/"+name+"_"+str(index) if index else name


def texture_id(name,index):
    return "minecraft:"+R3+name+"_"+str(index) if index else "minecraft:block/"+name


def write_json(file,obj):
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def write_png(path,im):
    path.parent.mkdir(parents=True,exist_ok=True)
    im.save(path,compress_level=6)


def variant_counts(van):
    names=set(BONDS)|CORALS|RAW|set(DYED)|set(ORESHOST)|GRASSES
    names.update(Path(f).stem for f in van.names if f.startswith(TEXTURES) and f.endswith(".png") and CROP.fullmatch(Path(f).stem))
    return {name:(3 if name in GRASSES or CROP.fullmatch(name) else 4)
            for name in sorted(names) if TEXTURES+name+".png" in van.names}


def host_image(out,host,i):
    with Image.open(png_path(out,host_name(host,i))) as im:
        return rgb(im)


def paint_variants(out,name,num,ref,intact=None):
    anchor=None
    for i in range(num):
        if name in ORESHOST:
            host=ORESHOST[name]
            main=ore(name,i,host_image(out,host,i))
            face=Image.fromarray(byte(main))
            if host=="deepslate":
                cap=ore(name,i,host_image(out,"deepslate_top",i))
                write_png(out/(ASSETS+"textures/"+R3+name+"_cap_"+str(i)+".png"),Image.fromarray(byte(cap)))
        elif name in GRASSES or CROP.fullmatch(name):
            face=plant(name,i,ref)
        else:
            if name in BONDS:
                a=brickwork(name,i,ref)
            elif name in CORALS or name in RAW:
                a=whole_clasts(name,i,ref)
            else:
                a=textile(DYED[name],name,i,ref)
            if i==0:
                anchor=close_edges(a) if name in BONDS else rotational_rim(a)
                if intact is not None:
                    anchor=mix_rim(anchor,intact,width=3)
            face=Image.fromarray(byte(anchor if i==0 else mix_rim(a,anchor)))
        write_png(image_path(out,name,i),face)


def state_entries(state):
    return state["variants"].values() if "variants" in state else (p["apply"] for p in state["multipart"])


def as_list(entry):
    return entry if isinstance(entry,list) else [entry]


def resolver(out,van,loose):
    @lru_cache(None)
    def resolve(rid):
        key=MODELS+rid.split(":")[-1]+".json"
        if loose and (out/key).is_file():
            model=json.loads((out/key).read_bytes())
        elif key in van.names:
            model=van.obj(key)
        else:
            return {}
        slots=resolve(model["parent"]).copy() if "parent" in model else {}
        slots.update(model.get("textures",{}))
        return slots
    return resolve


def direct_block_slots(slots):
    return {k:v.split(":")[-1][6:] for k,v in slots.items() if v.split(":")[-1].startswith("block/")}


def controlled_states(counts):
    states=set(counts)|{c.replace("_wool","_carpet") for c in DYED if c.endswith("_wool")}
    states.update(("wheat","carrots","potatoes","beetroots","potted_fern"))
    for n in BONDS:
        stone=n[:-1] if n.endswith("bricks") else n
        states.update(stone+"_"+shape for shape in ("slab","stairs","wall","fence"))
    return states


def make_states(out,van,counts):
    get=resolver(out,van,False)
    models=set()
    changes=set()
    for block in sorted(controlled_states(counts)):
        file=STATES+block+".json"
        if file not in van.names:
            continue
        state=van.obj(file)
        touched=False
        def options(entry):
            nonlocal touched
            result=[]
            for p in as_list(entry):
                rid=p["model"];short=rid.split("/")[-1]
                keys={k:v for k,v in direct_block_slots(get(rid)).items() if v in counts}
                if not keys:
                    result.append(p)
                    continue
                ns=set(keys.values())
                if len(ns)!=1:
                    raise ValueError((block,rid,ns))
                name=next(iter(ns))
                touched=True
                for i in range(counts[name]):
                    target="minecraft:"+R3+short+"_"+str(i) if i else rid
                    if name.startswith("deepslate_") and name in ORESHOST:
                        # The top section of the natural substrate exposes a different cleavage.
                        # Ores are cube_all in vanilla. Give these cubes a distinct matching cap.
                        cap="minecraft:"+R3+name+"_cap_"+str(i)
                        obj={"parent":"minecraft:block/cube_bottom_top",
                             "textures":{"top":cap,"bottom":cap,"side":texture_id(name,i)}}
                    elif i:
                        obj={"parent":rid,"textures":{k:texture_id(v,i) for k,v in keys.items()}}
                    else:
                        obj=None
                    if obj and target not in models:
                        write_json(out/(MODELS+target.split(":")[-1]+".json"),obj)
                        models.add(target)
                    result.append(dict(p,model=target,weight=p.get("weight",1)*WEIGHTS[i]))
            return result[0] if len(result)==1 else result
        if "variants" in state:
            state["variants"]={key:options(v) for key,v in state["variants"].items()}
        else:
            for part in state["multipart"]:
                part["apply"]=options(part["apply"])
        if touched:
            write_json(out/file,state)
            changes.add(block)
    return changes,len(models)


def treatment(name,base):
    if name in ORESHOST:return "inclusions in "+ORESHOST[name],"all variants touch their actual host"
    if name in BONDS:return "individually laid masonry","registered opposing course edges"
    if name in CORALS:return "coral cups and ridges","quarter-turn and reflection safe"
    if name in RAW:return "whole mineral clasts","quarter-turn and reflection safe"
    if name in DYED:return DYED[name],"quarter-turn and reflection safe"
    if name in GRASSES or CROP.fullmatch(name):return "native field plants","separate crossed-cutout silhouette"
    if decoration(name):return decoration(name),"registered source motif / cutout"
    if name in HOST_FACES:return base,"host and inclusions share edge texels"
    if "door" in name:return base,"hinge, windows and panel halves share registered UV"
    if "pane" in name or "glass" in name:return base,"edge and center UV / pane geometry"
    if name in ("grass_block_side","grass_block_side_overlay","grass_block_snow","podzol_side","mycelium_side"):
        return base,"soil/top cross section registered to substrate"
    return base,"original UV layout, state or artwork retained"


def inspect_graph(out,van):
    refs=defaultdict(set)
    states=[]
    get=resolver(out,van,True)
    for path in sorted(f for f in van.names if f.startswith(STATES) and f.endswith(".json")):
        block=Path(path).stem
        state=json.loads((out/path).read_bytes()) if (out/path).is_file() else van.obj(path)
        mids={p["model"] for e in state_entries(state) for p in as_list(e)}
        sprites={name for mid in mids for name in direct_block_slots(get(mid)).values()}
        for s in sprites:refs[s].add(block)
        states.append((block,len(mids),sorted(sprites)))
    return refs,states


def write_audit(out,van,counts,changed):
    ledger=out/"authoring/vanilla-coverage.csv"
    with ledger.open(encoding="utf8",newline="") as f:
        base={r["resource"]:r["method"] for r in csv.DictReader(f)}
    refs,states=inspect_graph(out,van)
    dest=out/"authoring/r3-block-audit.csv"
    n=0
    with dest.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(("kind","resource","treatment","variant_count_or_models","join_or_placement","state_or_texture_references"))
        for path in sorted(p for p in van.names if p.startswith(TEXTURES) and p.endswith(".png")):
            name=Path(path).stem
            if not (out/path).is_file():raise FileNotFoundError(path)
            style,join=treatment(name,base[path])
            matches=refs[name]
            runtime=[s for s in refs if s.rpartition("_")[0] in
                     ("lecani_timber/"+name,"lecani_variants/"+name) and s.rpartition("_")[2].isdigit()]
            choices=counts.get(name,1+len(runtime))
            w.writerow(("texture",name,style,choices,join," ".join(sorted(matches))))
            n+=1
        for block,models,sprites in states:
            change="R3 material choices" if block in changed else "existing selected state and UVs"
            w.writerow(("blockstate",block,change,models,"placement and condition graph"," ".join(sprites)))
    return n,len(states)


def build_blocks(out,van,source):
    """Run after base block textures, natural/timber variants and coverage CSV exist."""
    out=Path(out)
    counts=variant_counts(van)
    def reference(path):
        approved=source/path
        return Image.open(approved).convert("RGBA") if approved.is_file() else van.image(path)
    for name,num in counts.items():
        parent=name[len("cracked_"):] if name.startswith("cracked_") else None
        intact=close_edges(brickwork(parent,0,reference(TEXTURES+parent+".png"))) if parent in BONDS else None
        paint_variants(out,name,num,reference(TEXTURES+name+".png"),intact)
    decor=Counter()
    for path in sorted(p for p in van.names if p.startswith(TEXTURES) and p.endswith(".png")):
        name=Path(path).stem;style=decoration(name)
        if style:
            tile=reference(path)
            if tile.size!=(16,16):
                raise ValueError((name,tile.size))
            write_png(out/path,decorated(name,style,tile))
            decor[style]+=1
    changed,models=make_states(out,van,counts)
    textures,states=write_audit(out,van,counts,changed)
    return {"audited_block_textures":textures,"audited_blockstates":states,"variant_materials":len(counts),
            "variant_states":len(changed),"new_and_rebound_models":models,
            "native_variant_faces":sum(counts.values()),"motif_redraws":dict(decor)}


def verify_blocks(out,van):
    """Verify the shipped pixels, graph selections and mixed material seams."""
    from timber import OAK_WEIGHTS, hearthland_oak
    out=Path(out)
    counts=variant_counts(van)
    metrics=Counter()
    def read(path):
        with Image.open(path) as im:
            assert im.size==(64,64),path
            return np.asarray(im.convert("RGBA"))
    def equal(a,b,context):
        if not np.array_equal(a,b):
            raise AssertionError(context)
        metrics["exact_join_checks"]+=1
    def sides(a,b,context):
        equal(a[:,0],b[:,-1],context+" horizontal")
        equal(a[0],b[-1],context+" vertical")
    for name,n in counts.items():
        images=[read(image_path(out,name,i)) for i in range(n)]
        assert len({a.tobytes() for a in images})==n,name
        metrics["distinct_variant_faces"]+=n
        cutout=name in GRASSES or CROP.fullmatch(name)
        for i,a in enumerate(images):
            if cutout:
                coverage=(a[:,:,3]>127).mean()
                assert .01<coverage<.8 and a[-1,:,3].any(),(name,coverage)
                continue
            assert a[:,:,3].min()==255,name
            for b in images:
                sides(a,b,name)
                if name in DYED or name in CORALS or name in RAW:
                    for k in (1,2,3):
                        sides(np.rot90(a,k),b,name+" rotated")
            if name in ORESHOST:
                host=ORESHOST[name]
                for hi in range(4):
                    h=read(png_path(out,host_name(host,hi)))
                    sides(a,h,name+" to "+host)
                    if host=="deepslate":
                        cap=read(out/(ASSETS+"textures/"+R3+name+"_cap_"+str(i)+".png"))
                        top=read(png_path(out,host_name("deepslate_top",hi)))
                        sides(cap,top,name+" to cleavage cap")
                metrics["host_registered_ore_faces"]+=1
            if name.startswith("cracked_") and name in BONDS:
                parent=name[len("cracked_"):]
                for j in range(counts[parent]):
                    sides(a,read(image_path(out,parent,j)),name+" to intact bond")
    for side,host in (("grass_block_side","dirt"),("grass_block_snow","dirt"),
                      ("podzol_side","dirt"),("mycelium_side","dirt"),("dirt_path_side","dirt"),
                      ("crimson_nylium_side","netherrack"),("warped_nylium_side","netherrack")):
        a=read(png_path(out,side))
        for i in range(4):
            b=read(png_path(out,host_name(host,i)))
            equal(a[-1],b[0],side+" over "+host)
            equal(a[17:,0],b[17:,-1],side+" beside "+host)
            equal(a[17:,-1],b[17:,0],side+" beside "+host)
    get=resolver(out,van,False)
    actual=resolver(out,van,True)
    for block in sorted(controlled_states(counts)):
        path=STATES+block+".json"
        if path not in van.names:continue
        before=van.obj(path)
        if not (out/path).is_file():
            raise AssertionError("Missing variant state: "+block)
        after=json.loads((out/path).read_bytes())
        assert list(before)==list(after),block
        if "variants" in before:
            assert set(before["variants"])==set(after["variants"]),block
        else:
            assert [p.get("when") for p in before["multipart"]]==[p.get("when") for p in after["multipart"]],block
        for rule,actual_rule in zip(state_entries(before),state_entries(after)):
            offset=0; rendered=as_list(actual_rule)
            for place in as_list(rule):
                parent=place["model"]
                names=set(direct_block_slots(get(parent)).values()) & set(counts)
                if not names:
                    assert rendered[offset]==place,block
                    offset+=1
                    continue
                name=next(iter(names))
                for i in range(counts[name]):
                    p=rendered[offset];offset+=1
                    assert {k:v for k,v in p.items() if k not in ("model","weight")}=={
                        k:v for k,v in place.items() if k not in ("model","weight")},(block,p)
                    assert p["weight"]==WEIGHTS[i]*place.get("weight",1)
                    slots=direct_block_slots(actual(p["model"]))
                    assert texture_id(name,i).split("block/")[-1] in slots.values(),(block,name,slots)
                    if name in ORESHOST and ORESHOST[name]=="deepslate":
                        assert slots["top"]==slots["bottom"]=="lecani_r3/"+name+"_cap_"+str(i)
                    metrics["verified_placement_choices"]+=1
            assert offset==len(rendered),block
    state=json.loads((out/(STATES+"oak_planks.json")).read_bytes())["variants"][""]
    assert [p["weight"] for p in state]==list(OAK_WEIGHTS)
    assert sum(OAK_WEIGHTS[-2:])*32==sum(OAK_WEIGHTS)
    original=read(out/"authoring/masters/joinery/hearthland-oak.png")
    for i,place in enumerate(state):
        name=direct_block_slots(actual(place["model"]))["all"]
        im=read(png_path(out,name))
        base=np.asarray(hearthland_oak(i,False))
        mask=np.any(im!=base,axis=2)
        assert mask.sum()==(5 if i in (6,7) else 0),(i,mask.sum())
        if mask.any():
            yy,xx=np.where(mask)
            assert np.ptp(xx)==np.ptp(yy)==2
        assert np.max(abs(im[:,:,:3].mean((0,1))-original[:,:,:3].mean((0,1))))<1
    with (out/"authoring/r3-block-audit.csv").open(encoding="utf8",newline="") as f:
        audit=list(csv.DictReader(f))
    for kind,prefix,ext in (("texture",TEXTURES,".png"),("blockstate",STATES,".json")):
        catalog={Path(k).stem for k in van.names if k.startswith(prefix) and k.endswith(ext)}
        rows=[row["resource"] for row in audit if row["kind"]==kind]
        assert len(rows)==len(catalog) and set(rows)==catalog
        metrics["audited_"+kind+"s"]=len(rows)
    return dict(metrics)
