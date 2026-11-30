"""Saw-cut boards and deterministic Minecraft model choices for timber construction."""
from functools import lru_cache
from shutil import copyfile

import numpy as np
from PIL import Image

from materials import HERE, WOODS, X, Y, byte, lum, rgb, rgba, seed


WEIGHTS = (8,7,7,6,6,5,2,1)
OAK_WEIGHTS = (12,11,11,10,9,9,1,1)
WOOD_SHAPES = ("planks","slab","stairs","fence","fence_gate","pressure_plate","button")
MODEL_DIR = "assets/minecraft/models/block/lecani_timber/"
TEXTURE_DIR = "assets/minecraft/textures/block/"
BASE = "minecraft:block/lecani_timber/"


@lru_cache(None)
def strips():
    sheet = Image.open(HERE/"masters/joinery/timber.png")
    return [lum(rgb(sheet.crop((x*96,y*24,x*96+96,y*24+24))))
            for y in range(8) for x in range(2)]


def board_tone(mat, wood):
    return mat.tone(wood+"_planks")*.80 + {
        "oak": (167,126,73), "spruce": (115,84,54), "birch": (201,182,132),
        "acacia": (179,97,63), "cherry": (203,153,145), "warped": (43,119,114),
        "crimson": (108,56,82), "bamboo": (181,166,77)
    }.get(wood,mat.tone(wood+"_planks"))*np.ones(3)*.20


@lru_cache(None)
def hearthland_oak(index, with_twigs=True):
    original=rgb(Image.open(HERE/"masters/joinery/hearthland-oak.png"))
    open_grain=rgb(Image.open(HERE/"masters/joinery/open-oak.png"))
    rng=np.random.RandomState(seed("hearthland-continuous-grain-"+str(index)))
    result=original.copy()
    # Sample one continuous piece of wood for each course. The bounds omit the
    # original butt joints and knot centers; counter-grain shoulders remain visible.
    cuts=((original,0,15,63),(open_grain,16,2,94),(original,32,23,63),
          (open_grain,48,3,88),(open_grain,0,5,91),(open_grain,16,3,94))
    patterns=((0,1,2,3),(1,4,5,0),(2,1,3,5),(3,0,1,2),
              (5,2,4,1),(0,3,5,4),(1,2,0,3),(4,5,3,2))
    sweep=(-1,0,1,1,-1,0)
    shared=original[:,39].copy()
    for row in range(4):
        target=original[row*16:row*16+14]
        cut=patterns[index][row]
        sheet,y0,left,right=cuts[cut]
        average=target.mean((0,1))
        profile=shared[row*16:row*16+14]
        # Use a native, figured grain cross-section at the boundary. Choose crop
        # endpoints with similar annual-ring heights; a full-wall average flattens
        # the grain and produces a visible stripe down every block boundary.
        candidates=[]
        for _ in range(16):
            length=int(rng.uniform(.69,1.)*(right-left))
            x0=rng.randint(left,right-length+1)
            strip=sheet[y0:y0+14,x0:x0+length]
            # Neighboring open cathedral shoulders run in the same direction
            # on each course, instead of meeting nose to nose to form a false knot.
            if sweep[cut] and sweep[cut]!=(-1 if row%2==0 else 1):
                strip=strip[:,::-1]
            contrast=np.clip(target.std((0,1))/np.maximum(1,strip.std((0,1))),.6,1.7)
            strip=(strip-strip.mean((0,1)))*contrast+average
            score=np.mean(abs(strip[:,0]-profile))+np.mean(abs(strip[:,-1]-profile))
            candidates.append((score,strip))
        strip=min(candidates,key=lambda c:c[0])[1]
        band=rgb(Image.fromarray(byte(strip)).resize((64,14),Image.Resampling.LANCZOS))
        result[row*16:row*16+14]=band
        # The dark seam and lit lip are also continuous strips of the old oak.
        for y in (row*16+14,row*16+15):
            result[y]=original[y] if (row+index)%2 else original[y,::-1]
        if index%2==0 and row==(index//2+1)%4:
            seam=rng.randint(10,54)
            result[row*16+1:row*16+14,seam]*=.73
            result[row*16+1:row*16+14,seam+1]+=5
    # Add smooth local corrections to the relief so grain contrast survives up
    # to both ends of a board. Neighboring random picks have identical edge texels.
    left=(1-np.minimum(X/8.,1))**2
    right=(1-np.minimum((63-X)/8.,1))**2
    result+=(shared-result[:,0])[:,None,:]*left[:,:,None]+(shared-result[:,-1])[:,None,:]*right[:,:,None]
    if with_twigs and index in (6,7):
        cx,cy=(19,23) if index==6 else (47,55)
        # A tiny transverse pin knot interrupts one grain line on a rare board.
        kernel=np.array([[0,.34,0],[.55,1.,.35],[0,.22,0]])
        if index == 7:
            kernel = kernel.T
        result[cy-1:cy+2,cx-1:cx+2]-=kernel[:,:,None]*np.array([36,28,18])
    return rgba(result)


def boards(wood, index, mat):
    if wood=="oak":
        return hearthland_oak(index)
    mosaic = wood == "bamboo_mosaic"
    species = "bamboo" if mosaic else wood
    tone = board_tone(mat,species)
    rng = np.random.RandomState(seed(wood+"-boards-"+str(index)))
    base = np.empty((64,64,3))
    family = seed(wood)%16
    for row in range(4):
        y = np.arange(16)[:,None]
        x = np.arange(64)[None,:]
        sample = strips()[(family+row*5+index*3)%16]
        sx = (np.arange(64)*(1 if species!="spruce" else 0.8) + rng.randint(0,96)).astype(int)%96
        sy = (np.arange(16)*1.35+rng.randint(0,4)).astype(int)%24
        a = sample[np.ix_(sy,sx)]
        a = a-a.mean()
        if species in ("oak","acacia","jungle","mangrove"):
            for _ in range(5):
                x0,y0 = rng.randint(4,52),rng.randint(3,14)
                width = rng.randint(4,11)
                a[y0,x0:x0+width] += rng.choice((-8,7))
                a[y0-1,x0+width-2:x0+width] += 3
        # Straight-grained quiet boards form the majority. End joints seldom occupy the same course.
        if species in ("spruce","dark_oak","crimson","warped"):
            a += ((y+np.rint(np.sin(x*.075+row)*.8)+row)%7==0)*-4
        if species in ("birch","pale_oak","cherry"):
            a *= .70
        if species == "bamboo":
            a *= .53
            a += np.where((y%8)==0,-10,np.where((y%8)==1,6,0))
        if row in rng.choice(4,1+index%2,replace=False):
            joint = rng.randint(9,55)
            a[:,joint] -= 20
            a[:,joint+1] += 6
        if index>=6 and row==(family+index)%4 and species!="bamboo":
            cx,cy=rng.randint(18,47),rng.randint(6,10)
            radii=((x-cx)/(4.8 if index==7 else 3.4))**2+((y-cy)/1.8)**2
            a -= np.where(radii<.5,23,np.where((radii>.9)&(radii<1.7),9,0))
            a += np.where((radii>=.5)&(radii<=.9),7,0)
        a += rng.randint(-5,6)
        a[0,:] -= 16
        a[1,:] += 5
        a[-1,:] -= 5
        base[row*16:row*16+16] = tone+a[:,:,None]*np.array([1.06,.92,.76])
    if mosaic:
        # Two orthogonal laminated bundles continue across adjacent bamboo mosaic blocks.
        transposed=base.transpose(1,0,2).copy()
        swap=(X//32+Y//32)%2==1
        base[swap]=transposed[swap]
    else:
        # A common horizontal cross-section avoids dark block-wide end seams.
        profile=np.rint(2*np.sin(Y[:,0]*.91+family))
        profile+=np.where(Y[:,0]%16==0,-16,np.where(Y[:,0]%16==1,5,np.where(Y[:,0]%16==15,-5,0)))
        shared=tone+profile[:,None]*np.array([.93,.82,.68])
        border=np.minimum(X,63-X)
        factor=np.clip(border/4,0,1)[:,:,None]
        base=shared[:,None,:]*(1-factor)+base*factor
    return rgba(base)


def bark_version(image, key, index):
    if image.height > image.width:
        out = Image.new("RGBA",image.size)
        for y in range(0,image.height,image.width):
            frame = image.crop((0,y,image.width,y+image.width))
            out.paste(bark_version(frame,key,index),(0,y))
        return out
    a = rgb(image)
    moved = np.roll(a, (index*9, (index*17)%64), axis=(0,1))
    if index == 2:
        moved = np.flip(moved,1)
    border = np.minimum.reduce([X,Y,63-X,63-Y])
    factor = np.clip((border-2)/7,0,1)[:,:,None]
    return rgba(a*(1-factor)+moved*factor)


def write_timber(out, van, mat, write_json, save):
    shapes = {}
    surface_info = {}
    for wood in WOODS:
        texture = wood+"_planks"
        weights = OAK_WEIGHTS if wood == "oak" else WEIGHTS
        surface_info[texture] = (wood,weights)
        for shape in WOOD_SHAPES:
            shapes[wood+"_"+shape] = (texture,weights)
        for stripped in ("","stripped_"):
            stem = wood in ("warped","crimson")
            side = stripped+wood+("_stem" if stem else "_log")
            if "assets/minecraft/textures/block/"+side+".png" not in van.names:
                continue
            surface_info[side] = (None,(3,2,2,1))
            for name in (side,stripped+wood+("_hyphae" if stem else "_wood")):
                shapes[name] = (side,(3,2,2,1))
    surface_info["bamboo_mosaic"] = ("bamboo_mosaic",WEIGHTS)
    for name in ("bamboo_mosaic","bamboo_mosaic_stairs","bamboo_mosaic_slab"):
        shapes[name] = ("bamboo_mosaic",WEIGHTS)
    for texture,(wood,weights) in surface_info.items():
        original = out/(TEXTURE_DIR+texture+".png")
        for index in range(len(weights)):
            if wood is None and not index:
                continue
            image=boards(wood,index,mat) if wood is not None else bark_version(Image.open(original),texture,index)
            target = original if not index else out/(TEXTURE_DIR+"lecani_timber/"+texture+"_"+str(index)+".png")
            save(image,target)
            if index and original.with_suffix(".png.mcmeta").is_file():
                copyfile(original.with_suffix(".png.mcmeta"),target.with_suffix(".png.mcmeta"))
    for family,texture in (("cobblestone","cobblestone"),("mossy_cobblestone","mossy_cobblestone"),
            ("stone_brick","stone_bricks"),("mossy_stone_brick","mossy_stone_bricks"),("deepslate_brick","deepslate_bricks")):
        for shape in ("stairs","slab","wall"):
            shapes[family+"_"+shape] = (texture,(2,1,1,1))
    generated = set()
    for block,(texture,weights) in shapes.items():
        state_path = "assets/minecraft/blockstates/"+block+".json"
        if state_path not in van.names:
            continue
        state = van.obj(state_path)
        def options(entry):
            originals = entry if isinstance(entry,list) else [entry]
            result = []
            for placement in originals:
                short = placement["model"].split("/")[-1]
                model = van.obj("assets/minecraft/models/block/"+short+".json")
                keys = [k for k,v in model.get("textures",{}).items() if v.split(":")[-1]=="block/"+texture]
                if not keys:
                    # Bamboo railings use a separate tied-pole atlas with its own UV layout.
                    result.append(placement)
                    continue
                for i,weight in enumerate(weights):
                    target = placement["model"] if i==0 else BASE+short+"_"+str(i)
                    if i and target not in generated:
                        folder = "lecani_timber" if texture in surface_info else "lecani_variants"
                        tex = "minecraft:block/"+folder+"/"+texture+"_"+str(i)
                        write_json(out/(MODEL_DIR+short+"_"+str(i)+".json"),
                                   {"parent": placement["model"], "textures": {k:tex for k in keys}})
                        generated.add(target)
                    result.append(dict(placement,model=target,weight=weight*placement.get("weight",1)))
            return result[0] if len(result)==1 else result
        if "variants" in state:
            state["variants"] = {k:options(v) for k,v in state["variants"].items()}
        else:
            for part in state["multipart"]:
                part["apply"] = options(part["apply"])
        write_json(out/state_path,state)
    return len(generated)
