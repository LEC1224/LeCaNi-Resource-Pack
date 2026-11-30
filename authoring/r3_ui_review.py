"""Validate the UI rendering contracts and compose a review sheet from installed pack sprites."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from r3_ui import FAMILY_ROOTS, GUI, SCALE, classify, slot_locations, write_ui
from server import BUTTONS, HUD, TEX
from sprites import animation_grid


def open_art(out, path):
    with Image.open(out/path) as im:
        return im.convert("RGBA")


def luminance(color):
    v = np.array(color,dtype=float)/255
    linear = np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4)
    return linear @ np.array([.2126, .7152, .0722])


def verify_ui(out, van, source):
    out = Path(out)
    with (out/"authoring/r3-ui-audit.csv").open(encoding="utf8", newline="") as f:
        rows = {r["resource"]:r for r in csv.DictReader(f)}
    paths = {p for p in van.names if p.startswith(FAMILY_ROOTS) and p.endswith(".png")}
    assert set(rows) == paths
    counts = Counter()
    original_atlas = Image.open(Path(source)/(GUI+"widgets.png")).convert("RGBA")
    for path in sorted(paths):
        ref = van.image(path)
        family = rows[path]["art_treatment"]
        assert family == classify(path[len(TEX):])
        if family == "Inherited title or panorama":
            assert not (out/path).exists(), path
            counts["inherited"] += 1
            continue
        art = open_art(out,path)
        assert art.size == tuple(v*SCALE for v in ref.size), path
        counts["included"] += 1
        if path+".mcmeta" in van.names:
            meta = van.obj(path+".mcmeta")
            after = json.loads((out/(path+".mcmeta")).read_text(encoding="utf8"))
            assert after.get("gui") == meta.get("gui"), path
            if "animation" in meta:
                expected = [tuple(c*SCALE for c in rect) for rect in animation_grid(ref,meta)]
                assert animation_grid(art,after) == expected, path
                assert after["animation"].get("frames") == meta["animation"].get("frames"), path
                counts["animation frame rectangles"] += len(expected)
            else:
                assert after == meta, path
            counts["metadata contracts"] += 1
        if family in ("Game-composited mask","Wordmark","Original world preview"):
            expected = ref.resize(art.size, Image.Resampling.NEAREST)
            assert np.array_equal(expected, art), path
            counts["compositor and identity resources"] += 1
        if family in ("Server widget","Inventory layout","Item pocket","Inlaid control","Recipe emblem",
                      "Meter","Menu control","Menu surface","Tooltip"):
            if family == "Server widget":
                name = Path(path).stem
                box = HUD.get(name) or BUTTONS[name]
                ref = original_atlas.crop(box).resize(ref.size,Image.Resampling.NEAREST)
            expected = ref.getchannel("A").resize(art.size, Image.Resampling.NEAREST)
            assert not ImageChops.difference(expected,art.getchannel("A")).getbbox(), path
            counts["exact alpha layouts"] += 1
        if family == "Workstation overlay":
            src=np.asarray(ref)
            backdrop=np.all(src==(198,198,198,255),axis=2)
            if backdrop.any():
                dst=np.asarray(art)
                # The center of each ex-matte game pixel is clear. Boundary pixels may
                # carry part of a newly drawn antialias-free diagonal.
                assert (dst[2::4,2::4,3][backdrop]==0).mean() > .95, path
                counts["keyed workstation indicators"] += 1
        if family == "Inventory layout":
            for y,x in slot_locations(ref):
                # Sample a tiny upper chamfer and bottom lip of every discovered well.
                top = np.array(art.getpixel(((x+8)*4,y*4)))[:3].mean()
                bottom = np.array(art.getpixel(((x+8)*4,(y+18)*4-1)))[:3].mean()
                assert bottom-top>20, (path,x,y)
                counts["placed pockets"] += 1
        name = Path(path).stem
        if family == "Jewel heart" and "half" in name:
            full = open_art(out,path.replace("_half","_full") if "_half" in name else
                            path.replace("/half","/full"))
            assert art.crop((20,0,36,36)).getbbox() is None, path
            assert np.array_equal(art.crop((0,0,20,36)),full.crop((0,0,20,36))), path
            counts["half-heart overlays"] += 1
        if family == "Server widget" and name in ("button","button_highlighted"):
            rgb = np.asarray(art)[12:-12,12:-12,:3]
            # With the normal white label, 95% of its usable face must clear 4.5:1.
            contrast = 1.05/(np.percentile(luminance(rgb),95)+.05)
            assert contrast >= 4.5, (name,contrast)
        for token in ("_highlighted","_blinking","_disabled","_selected"):
            if token not in name:
                continue
            base = str(Path(path).with_name(name.replace(token,"")+".png")).replace("\\","/")
            if base not in rows:
                continue
            other_ref = van.image(base)
            if other_ref.size != ref.size or np.array_equal(other_ref,ref):
                continue
            other = open_art(out,base)
            assert not np.array_equal(art,other), (path,base)
            counts["distinct control and blink states"] += 1
    return dict(counts)


def font(size, heavy=False):
    for path in (("C:/Windows/Fonts/segoeuib.ttf" if heavy else "C:/Windows/Fonts/segoeui.ttf"),
                 ("DejaVuSans-Bold.ttf" if heavy else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(path,size)
        except OSError:
            pass
    return ImageFont.load_default()


def preview(out, path):
    out = Path(out)
    canvas = Image.new("RGBA",(1260,790),(37,34,31,255))
    d = ImageDraw.Draw(canvas)
    caption = lambda pos,title: d.text(pos,title,font=font(17,True),fill=(231,218,192))
    small = lambda pos,title: d.text(pos,title,font=font(15),fill=(195,184,164))

    def gui(key):
        return open_art(out,GUI+key+".png")

    def fit(im, size):
        return im.resize(size,Image.Resampling.LANCZOS)

    def place(key,x,y,w=None,h=None):
        im=gui(key)
        canvas.alpha_composite(fit(im,(w,h)) if w is not None else im,(x,y))

    def item(target,x,y,key,unit):
        im=open_art(out,TEX+"item/"+key+".png")
        target.alpha_composite(fit(im,(unit*16,unit*16)),(x*unit,y*unit))

    d.text((26,12),"Inventory and HUD",font=font(31,True),fill=(243,229,202))
    d.text((1240,29),"LeCaNi  /  Java 1.21.11  /  texture composites",font=font(15),
           fill=(191,178,151),anchor="ra")
    d.line((26,66,1234,66),fill=(97,85,66))
    crafting = gui("container/crafting_table").crop((0,0,704,664))
    furnace = gui("container/furnace").crop((0,0,704,664))
    for screen in (crafting,furnace):
        for i,key in enumerate(("diamond_pickaxe","copper_axe","iron_ingot","gold_ingot","emerald",
                                "lapis_lazuli","apple","diamond_sword","bread")):
            item(screen,8+18*i,142,key,4)
    for x in (30,48,66):
        item(crafting,x,17,"iron_ingot",4)
    for y in (35,53):
        item(crafting,48,y,"stick",4)
    item(crafting,124,35,"iron_pickaxe",4)
    item(furnace,56,17,"raw_iron",4)
    item(furnace,56,53,"coal",4)
    item(furnace,116,35,"iron_ingot",4)
    furnace.alpha_composite(gui("sprites/container/furnace/lit_progress"),(56*4,36*4))
    prog=gui("sprites/container/furnace/burn_progress")
    furnace.alpha_composite(prog.crop((0,0,prog.width*2//3,prog.height)),(79*4,34*4))
    for screen,label,x in ((crafting,"Crafting",26),(furnace,"Furnace",424)):
        caption((x,80),label)
        screen_draw=ImageDraw.Draw(screen)
        screen_draw.text((31,13),label,font=font(31),fill=(64,64,64))
        screen_draw.text((31,274),"Inventory",font=font(31),fill=(64,64,64))
        canvas.alpha_composite(fit(screen,(374,353)),(x,113))

    caption((832,80),"Controls")
    for i,(state,title) in enumerate((("button","Default"),("button_highlighted","Focused"),
                                      ("button_disabled","Disabled"))):
        y=115+i*47
        place("sprites/widget/"+state,832,y,396,39)
        d.text((1030,y+19),title,font=font(16,True),fill=(250,246,230) if i<2 else (160,153,143),anchor="mm")
    caption((832,277),"Status effects")
    for i,key in enumerate(("speed","strength","night_vision","absorption","poison","wither",
                            "resistance","fire_resistance")):
        bg="sprites/hud/effect_background"
        x=832+i*49
        place(bg,x,318,45,45)
        im=open_art(out,TEX+"mob_effect/"+key+".png")
        canvas.alpha_composite(fit(im,(34,34)),(x+5,323))
    caption((832,391),"Map markers")
    for i,key in enumerate(("player","red_banner","ocean_monument","woodland_mansion","trial_chambers",
                            "desert_village","red_x","target_point")):
        im=open_art(out,TEX+"map/decorations/"+key+".png")
        canvas.alpha_composite(fit(im,(40,40)),(834+i*49,422))

    d.line((26,496,1234,496),fill=(97,85,66))
    caption((26,514),"Survival hotbar")
    for i in range(10):
        for y,key in ((561,"armor_"+("full" if i<6 else ("half" if i==6 else "empty"))),
                      (592,"heart/container"),(624,"food_"+("full" if i<7 else "empty"))):
            place("sprites/hud/"+key,30+i*30,y,34,34)
        if i<8:
            place("sprites/hud/heart/"+("full" if i<7 else "half"),30+i*30,592,34,34)
    place("sprites/hud/experience_bar_background",28,665,560,15)
    bar=gui("sprites/hud/experience_bar_progress")
    canvas.alpha_composite(fit(bar.crop((0,0,bar.width//2,bar.height)),(280,15)),(28,665))
    place("sprites/hud/hotbar",26,692,564,68)
    place("sprites/hud/hotbar_selection",24,689,74,72)
    for i,k in enumerate(("diamond_pickaxe","iron_sword","copper_axe","apple","iron_ingot","bread","emerald")):
        art=open_art(out,TEX+"item/"+k+".png")
        canvas.alpha_composite(fit(art,(46,46)),(35+62*i,704))

    caption((632,514),"Health states")
    for i,(label,key) in enumerate((("Normal",""),("Poison","poisoned_"),("Frozen","frozen_"),
                                    ("Absorption","absorbing_"),("Wither","withered_"),("Mount","vehicle_"))):
        y=554+i*34
        small((632,y+2),label)
        for j,fill in enumerate(("full","half")):
            x=717+j*37
            place("sprites/hud/heart/"+("vehicle_container" if key=="vehicle_" else "container"), x,y,32,32)
            place("sprites/hud/heart/"+key+fill,x,y,32,32)
    caption((834,514),"Sign editing")
    for i,key in enumerate(("oak","birch","warped")):
        place("hanging_signs/"+key,834+126*i,562,114,114)
        small((836+126*i,687),key.capitalize())
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.convert("RGB").save(path,optimize=True)


def contact_sheets(out, van, directory):
    """Review all resources in groups. Also expose masks against a neutral checkerboard."""
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    keys=sorted(k for k in van.names if k.endswith(".png") and k.startswith(FAMILY_ROOTS))
    cols, rows, width, height=10,10,120,91
    for page, start in enumerate(range(0,len(keys),cols*rows)):
        sheet=Image.new("RGB",(cols*width,rows*height),(44,42,38))
        d=ImageDraw.Draw(sheet)
        for j,k in enumerate(keys[start:start+cols*rows]):
            rel=k[len(TEX):]
            art=open_art(out,k) if (out/k).exists() else van.image(k)
            bounds=art.getbbox()
            art=art.crop(bounds) if bounds else art
            art.thumbnail((width-8,height-29),Image.Resampling.LANCZOS)
            x=(j%cols)*width
            y=(j//cols)*height
            d.rectangle((x+1,y+1,x+width-2,y+height-2),fill=(76,72,65))
            sheet.paste(art,(x+(width-art.width)//2,y+(height-26-art.height)//2),art)
            label=Path(rel).stem.replace("_"," ")
            d.text((x+3,y+height-23),label[:20],font=font(9),fill="white")
            d.text((x+3,y+height-13),label[20:40],font=font(9),fill="white")
        sheet.save(directory/("interface-%02d.jpg"%(page+1)),quality=90)


if __name__ == "__main__":
    from build import Vanilla
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--contact-dir", type=Path)
    args=parser.parse_args()
    vanilla=Vanilla(args.jar,args.assets)
    if args.build:
        write_ui(args.out,vanilla,args.server)
    print(json.dumps(verify_ui(args.out,vanilla,args.server),indent=2))
    if args.preview:
        preview(args.out,args.preview)
    if args.contact_dir:
        contact_sheets(args.out,vanilla,args.contact_dir)
