"""Build the Java 1.21.11 variant from an installed client and the authoritative server pack."""
import argparse
import csv
import io
import json
import os
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from audit import audit,layered_sources
from details import workshop,standard_tool
from masonry import MASONRY, dressed
from held_tools import write_tools
from panes import write_panes
from timber import write_timber
from r3_special import build_special
from r3_blocks import build_blocks
from r3_items import build_items
from r3_registry import verify_registry
from r3_ui import write_ui
from joinery import joinery_asset
from workshop_surfaces import workshop_surface
from block_paint import paint_block
from materials import Materials,NATURAL_VARIANTS,variants,rgb,rgba,byte,lum,X,Y,close_edges,match_color,surface
from server import TEX,ARMOR,HUD,BUTTONS,PAINTINGS,print_painting,colosseum,special_block,write_ctm,write_languages
from sprites import render_asset,raster,palette_scale,animation_grid

HERE=Path(__file__).resolve().parent
OUTPUT=HERE.parent
TITLE="LeCaNi Immersive Resource Pack"
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")

class Vanilla:
    def __init__(self,jar,prism_assets):
        self.jar=zipfile.ZipFile(jar);self.index={}
        raw=json.loads((prism_assets/"indexes/29.json").read_bytes())["objects"]
        for key,record in raw.items():
            if key.startswith("minecraft/") and (key.endswith(".png") or key.endswith(".png.mcmeta")):
                h=record["hash"];self.index["assets/"+key]=prism_assets/"objects"/h[:2]/h
        self.names=set(self.jar.namelist())|set(self.index)
        version=json.loads(self.read("version.json"))
        assert version["id"]=="1.21.11" and version["pack_version"]["resource_major"]==75
        self.palettes=set();self.templates=set()
        for name in self.names:
            if not(name.startswith("assets/minecraft/atlases/") and name.endswith(".json")):continue
            for rule in json.loads(self.read(name))["sources"]:
                if rule["type"].endswith("paletted_permutations"):
                    path=lambda n:TEX+n.split(":")[-1]+".png"
                    self.palettes.add(path(rule["palette_key"]));self.palettes.update(path(x) for x in rule["permutations"].values())
                    self.templates.update(path(x) for x in rule["textures"])
    def read(self,key):return self.index[key].read_bytes() if key in self.index else self.jar.read(key)
    def image(self,key):return Image.open(io.BytesIO(self.read(key))).convert("RGBA")
    def obj(self,key):return json.loads(self.read(key))

def save(im,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if im.mode=="RGBA" and im.getchannel("A").getextrema()==(255,255):im=im.convert("RGB")
    im.save(path,compress_level=6)

def natural_side(k,mat):
    if k not in ("mycelium_side","podzol_side","crimson_nylium_side","warped_nylium_side","dirt_path_side","dirt_path_top"):return None
    base=rgb(mat.tile("netherrack" if "nylium" in k else "dirt"))
    if k=="dirt_path_top":return rgba(match_color(surface("packed_mud"),mat.tone(k),.92))
    topname={"mycelium_side":"mycelium_top","podzol_side":"podzol_top","crimson_nylium_side":"crimson_nylium","warped_nylium_side":"warped_nylium","dirt_path_side":"packed_mud"}[k]
    canopy=rgb(mat.tile(topname))
    edge=10+3*np.sin(X*2*np.pi/64)+2*np.cos(X*12*np.pi/64)
    blend=np.clip((edge-Y+.5),0,1)[:,:,None]
    return rgba(close_edges(base*(1-blend)+canopy*blend,True,False))

def legacy_for(source,path):
    prefix=TEX+"entity/equipment/"
    if path.startswith(prefix):
        for old,new in ARMOR.items():
            if path==prefix+new+".png":return source/(TEX+"models/armor/"+old+".png")
    if path==TEX+"item/oak_sign.png":return source/(TEX+"item/sign.png")
    return None

def command_screen(source,ref,meta):
    icon=Image.open(source/(TEX+"block/command_block.png")).convert("RGBA")
    face=rgb(raster(icon,"block","block/command_block.png"))
    # Give only the old panel lights the current pulse clock.
    lights=(np.max(face,2)-np.min(face,2)>40)&(X>20)&(X<45)&(Y>21)&(Y<44)
    frames=animation_grid(ref,meta);out=Image.new("RGBA",(ref.width*4,ref.height*4))
    for i,rect in enumerate(frames):
        a=face.copy();a[lights]*=.90+.10*np.cos(i*2*np.pi/len(frames))
        out.paste(rgba(a),(rect[0]*4,rect[1]*4))
    return out

def create_asset(path,ref,meta,source,van,mat):
    rel=path[len(TEX):];group=rel.split("/")[0];k=Path(path).stem
    authored=source/path
    if path in van.palettes or group in ("colormap","font"):
        return None,"engine lookup or glyph data inherited"
    if group=="gui" and (rel.startswith("gui/title/background/") or k in ("minecraft","edition","mojangstudios")):
        return None,"authentic title artwork or indexed panorama inherited"
    if path in van.templates or group=="trims" or rel.startswith(("entity/banner/","entity/shield/")):
        return palette_scale(ref),"palette-safe pattern reconstruction"
    if group in ("block","item") and "door" in k:
        result=joinery_asset(k,group,mat)
        if result is not None:return result,"native two-block joinery and cutout artwork"
    if group=="block" or rel.startswith("entity/shulker/"):
        study=Image.open(authored).convert("RGBA") if group=="block" and authored.is_file() else ref
        result=workshop_surface(group,k,study)
        if result is not None:return result,"native workshop or shell artwork on the original UV layout"
    if group=="block":
        fitting=workshop(k)
        if fitting is not None:return fitting,"illustrated workshop face"
        if k=="command_block_front":return command_screen(source,ref,meta),"legacy illuminated command panel"
        if authored.exists() or k=="tinted_glass":
            im=Image.open(authored).convert("RGBA") if authored.exists() else Image.open(source/"assets/minecraft/optifine/ctm/glass/ztinted/0.png").convert("RGBA")
            result=special_block(k,im)
            if result is not None:return result,"native server material construction"
        result=mat.tile(k)
        if result is not None and len(animation_grid(ref,meta))==1:return result,"authored terrain, mineral or material family"
        result=natural_side(k,mat)
        if result is not None:return result,"continuous shared terrain side"
        if k=="magma":
            frames=animation_grid(ref,meta);out=Image.new("RGBA",(ref.width*4,ref.height*4));a=surface("magma_block")
            for idx,rect in enumerate(frames):
                phase=rgb(ref.crop(rect)).mean((0,1));tone=match_color(a,phase,.42)
                bright=np.clip((a[:,:,0]-85)/90,0,1)
                tone+=bright[:,:,None]*np.sin(idx*2*np.pi/len(frames))*np.array([8,5,0])
                out.paste(rgba(tone),(rect[0]*4,rect[1]*4))
            return out,"animated volcanic plate study"
    if group=="item" and (HERE/"masters/items"/(k+".png")).exists():
        return Image.open(HERE/"masters/items"/(k+".png")).convert("RGBA"),"server inventory illustration"
    if group=="item":
        common=standard_tool(k)
        if common is not None:return common,"illustrated material-tier equipment or resource"
    if group=="painting":
        if k=="baroque":return colosseum(source),"recovered full-size Colosseum seating guide"
        if authored.exists() and k in PAINTINGS:return print_painting(Image.open(authored).convert("RGBA"),ref),"server artwork and signage, lossless integer sizing"
    if group=="gui" and (rel.startswith("gui/sprites/hud/") and k in HUD or rel.startswith("gui/sprites/widget/") and k in BUTTONS):
        box=HUD[k] if k in HUD else BUTTONS[k]
        art=Image.open(source/(TEX+"gui/widgets.png")).convert("RGBA").crop(box)
        if art.size!=ref.size:art=art.resize(ref.size,Image.Resampling.NEAREST)
        return raster(art,"gui",path),"server widget atlas port"
    if path==TEX+"misc/pumpkinblur.png":
        return Image.open(authored).convert("RGBA"),"full-resolution open central vignette"
    old=legacy_for(source,path)
    if old is not None:
        im=Image.open(old).convert("RGBA")
        return render_asset(im,group,path,meta),"server legacy asset on current UV layout"
    im=Image.open(authored).convert("RGBA") if authored.exists() else ref
    if group=="block":return paint_block(im,path,meta),"source color regions painted with native material studies"
    return render_asset(im,group,path,meta),"server-guided surface reconstruction" if authored.exists() and group!="painting" else "material and contour reconstruction"

def resource_path(rid,kind):
    name=rid.split(":")[-1]
    return "assets/minecraft/"+kind+"/"+name+".json"

def variation_models(van,out,mat):
    saved=set(); mapping={}
    for key in sorted(NATURAL_VARIANTS|MASONRY):
        statepath="assets/minecraft/blockstates/"+key+".json";state=van.obj(statepath)
        for cond,options in state["variants"].items():
            if cond=="snowy=true":continue
            first=(options if isinstance(options,list) else [options])[0]
            model=first["model"];short=model.split("/")[-1]
            model_data=van.obj(resource_path(model,"models"));new_options=[dict(first)]
            for i in (1,2,3):
                tex={}
                for face,value in model_data.get("textures",{}).items():
                    if value.startswith("#"):continue
                    old=value.split(":")[-1]
                    src=out/("assets/minecraft/textures/"+old+".png")
                    if not src.exists():continue
                    with Image.open(src) as original:
                        if original.size!=(64,64):continue
                        # Keep the grass fringe, snow, and soil cross-section vertically registered.
                        if old.endswith(("_side","_overlay","_snow")):continue
                        dest=old.rsplit("/",1)[0]+"/lecani_variants/"+old.split("/")[-1]+"_"+str(i)
                        tex[face]="minecraft:"+dest
                        if dest not in saved:
                            a=original.convert("RGBA")
                            arr=np.array(a,dtype=np.float32)
                            if arr[:,:,3].min()!=255:continue
                            img=dressed(key,i,mat) if key in MASONRY else rgba(variants(arr[:,:,:3],old,i))
                            save(img,out/("assets/minecraft/textures/"+dest+".png"));saved.add(dest)
                name="minecraft:block/lecani_variants/"+short+"_"+str(i)
                write_json(out/resource_path(name,"models"),{"parent":model,"textures":tex})
                option=dict(first);option["model"]=name;new_options.append(option)
            state["variants"][cond]=new_options
        write_json(out/statepath,state);mapping[key]=len(state["variants"])
    return len(saved),mapping

def build(args):
    source=args.server.resolve();out=OUTPUT;van=Vanilla(args.jar,args.assets);mat=Materials(van,source)
    write_json(out/"pack.mcmeta",{"pack":{"description":{"text":TITLE+"\nHearthland & Honey Limestone · 64× · r3 · Java 1.21.11"},"min_format":[75,0],"max_format":[75,0]}})
    shutil.copyfile(source/"pack.png",out/"pack.png")
    coverage=[];groups=Counter()
    for path in sorted(k for k in van.names if k.startswith(TEX) and k.endswith(".png")):
        group=path[len(TEX):].split("/")[0];ref=van.image(path)
        meta=van.obj(path+".mcmeta") if path+".mcmeta" in van.names else {}
        try:im,method=create_asset(path,ref,meta,source,van,mat)
        except Exception as exc:raise RuntimeError("Building "+path) from exc
        if im is not None:
            save(im,out/path);groups[group]+=1
            if meta:
                if "animation" in meta:
                    ratio=im.width/ref.width
                    for dim in ("width","height"):
                        if dim in meta["animation"]:meta["animation"][dim]=int(meta["animation"][dim]*ratio)
                write_json(out/(path+".mcmeta"),meta)
        coverage.append((path,"{}x{}".format(*ref.size),"{}x{}".format(*im.size) if im is not None else "inherited",method))
    count,models=variation_models(van,out,mat)
    write_timber(out,van,mat,write_json,save)
    write_tools(out,van,write_json)
    ctm=write_ctm(source,out);write_panes(out,van,source,write_json,save);write_languages(out)
    refinements=build_special(out,van)
    rows=audit(source,van,out,ctm)
    layered_sources(source,van,out)
    with (HERE/"vanilla-coverage.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["resource","vanilla_size","draft_size","method"]);w.writerows(coverage)
    blocks=build_blocks(out,van,source)
    items=build_items(out,van,source)
    refinements.update(write_ui(out,van,source))
    with (HERE/"r3-block-audit.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["kind"]=="texture":
                refinements[TEX+"block/"+row["resource"]+".png"]=row["treatment"]
    with (HERE/"r3-item-audit.csv").open(encoding="utf8") as f:
        refinements.update({row["resource"]:row["treatment"] for row in csv.DictReader(f) if row["kind"]=="texture"})
    with (HERE/"vanilla-coverage.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["resource","vanilla_size","draft_size","method"])
        writer.writerows((path,before,after,refinements.get(path,method)) for path,before,after,method in coverage)
    registry=verify_registry(out,van,write=True)
    print(json.dumps({"server_pngs":len(rows),"vanilla_pngs":len(coverage),"rendered":dict(groups),"additional_terrain_faces":count,"weighted_blocks":len(models),"ctm_tiles":len(ctm),"blocks":blocks,"items":items,"registry":registry},indent=2),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--server",required=True,type=Path);a.add_argument("--jar",required=True,type=Path);a.add_argument("--assets",required=True,type=Path);build(a.parse_args())
