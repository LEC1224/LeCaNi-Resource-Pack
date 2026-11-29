"""Native UV artwork for the workshop, lighting and shulker surfaces seen up close."""
import numpy as np
from PIL import Image, ImageDraw

from joinery import fitting
from materials import HERE, X, Y, byte, lum, rgb, rgba


LANTERNS=("lantern","soul_lantern","copper_lantern","exposed_copper_lantern",
          "weathered_copper_lantern","oxidized_copper_lantern")
HOPPERS=("hopper_top","hopper_inside","hopper_outside")
WIRE=("redstone_dust_line0","redstone_dust_line1","redstone_dust_dot","redstone_dust_overlay")
STATIONS=("smithing_table_front","smithing_table_side","smithing_table_top","blast_furnace_front",
          "smoker_front","crafter_top","loom_front","fletching_table_front","cartography_table_top")
STORAGE={"iron_block":"iron","gold_block":"brass","diamond_block":"stone","redstone_block":"redstone"}


def architecture(name,ref):
    small=np.asarray(ref.convert("RGBA"))
    tone=np.median(small[:,:,:3][small[:,:,3]>0],axis=0)
    col=lambda delta:tuple(byte(tone+delta))
    if name in STORAGE:
        im=plate(STORAGE[name],(64,64),tone,.38)
        d=ImageDraw.Draw(im)
        d.line(((0,63),(0,0),(63,0)),fill=col(13))
        d.line(((63,1),(63,63),(1,63)),fill=col(-21))
        return im
    if name.startswith("quartz_") or name.startswith("chiseled_quartz_block") or name=="dark_prismarine":
        im=plate("stone",(64,64),tone,.41);d=ImageDraw.Draw(im)
        if name=="quartz_pillar":
            for x in (5,20,36,52):
                d.line(((x,0),(x,63)),fill=col(-14),width=2);d.line(((x+2,0),(x+2,63)),fill=col(8))
        elif name=="quartz_bricks" or name=="dark_prismarine":
            size=32 if name=="quartz_bricks" else 16
            for y in range(0,64,size//2):
                d.line(((0,y),(63,y)),fill=col(-22))
                for x in range(-(y//(size//2)%2)*(size//2),64,size):
                    d.line(((x,y+1),(x,y+size//2-1)),fill=col(-19))
        elif name in ("quartz_pillar_top","chiseled_quartz_block_top"):
            for inset in (4,10,18,24):
                d.rectangle((inset,inset,63-inset,63-inset),outline=col(-13))
        elif name=="chiseled_quartz_block":
            for x in (7,31,55):
                d.line(((x,10),(x+6,10),(x+6,25),(x-4,25),(x-4,39),(x+6,39),(x+6,55)),fill=col(-18),width=3)
        return im
    age=""
    for prefix in ("exposed_","weathered_","oxidized_"):
        if name.startswith(prefix):age=prefix
    shape=name[len(age):]
    if shape not in ("copper","copper_block","cut_copper","chiseled_copper","copper_grate",
                     "copper_bulb","copper_bulb_lit","copper_bulb_powered","copper_bulb_lit_powered"):
        return None
    raw=rgb(fitting("copper").resize((64,64),Image.Resampling.LANCZOS))
    level=lum(raw);level-=level.mean()
    patina={"":.02,"exposed_":.37,"weathered_":.72,"oxidized_":.96}[age]
    mix=np.clip(patina-level/100,0,1)[:,:,None]
    metal=(np.array([185,110,76])*(1-mix)+np.array([82,158,132])*mix+level[:,:,None]*.47)
    im=rgba(metal);d=ImageDraw.Draw(im)
    dark=tuple(byte(metal.mean((0,1))-25));highlight=tuple(byte(metal.mean((0,1))+22))
    if shape=="copper_grate":
        for y in range(-4,69,12):
            for x in range(-3+(y%24//12)*6,68,12):
                points=[(x,y-4),(x+4,y),(x,y+4),(x-4,y)]
                d.polygon(points,fill=(0,0,0,0));d.line(points[:2],fill=dark)
    elif shape=="cut_copper":
        for y in (0,32):
            d.line(((0,y),(63,y)),fill=dark,width=2)
            for x in ((0,32) if y==0 else (16,48)):
                d.line(((x,y),(x,y+31)),fill=dark,width=2)
                d.line(((x+2,y+3),(x+2,y+30)),fill=highlight)
    elif shape.startswith("copper_bulb"):
        active="_lit" in shape
        for x in (8,35):
            for y in (8,35):
                d.rounded_rectangle((x,y,x+20,y+20),radius=4,fill=dark)
                d.rounded_rectangle((x+2,y+2,x+18,y+17),radius=3,fill=(247,170,76) if active else tuple(byte(np.array(dark)-10)))
                if active:d.line(((x+4,y+4),(x+13,y+4)),fill=(255,222,148),width=2)
        d.ellipse((29,29,35,35),fill=(177,59,42) if "powered" in shape else dark,outline=highlight)
    elif shape=="chiseled_copper":
        for x,y in ((32,7),(52,26),(32,47),(12,26)):
            d.polygon(((x,y-4),(x+6,y+2),(x,y+8),(x-6,y+2)),outline=dark,width=2)
        d.line(((22,32),(32,23),(42,32),(32,41),(22,32)),fill=highlight,width=2)
    else:
        for x in (4,59):
            for y in (4,59):
                d.ellipse((x-1,y-1,x+1,y+1),fill=dark);d.point((x,y-1),fill=highlight)
    return im


def station(name,ref):
    base=name[:-3] if name.endswith("_on") else name
    if name in ("crafter_top_triggered","crafter_top_crafting"):base="crafter_top"
    if base not in STATIONS:return None
    j=STATIONS.index(base);x=j%3*64;y=j//3*64
    master=Image.open(HERE/"masters/fittings/stations.png").convert("RGBA").crop((x,y,x+64,y+64))
    if name==base:return master
    if base=="crafter_top":
        pen=ImageDraw.Draw(master)
        color=(220,118,57) if name.endswith("triggered") else (246,172,84)
        for xx in (6,57):
            pen.rectangle((xx-1,5,xx+1,7), fill=color)
            pen.rectangle((xx-1,56,xx+1,58), fill=color)
        if name.endswith("crafting"):pen.line(((14,14),(49,14)),fill=(202,110,65))
        return master
    frames=ref.height//ref.width
    sheet=Image.new("RGBA",(64,64*frames))
    raw=np.asarray(master);light=raw[:,:,:3].mean(2)
    inside=((X>17)&(X<46)&(Y>28)&(Y<46)&(light<73)) if base=="blast_furnace_front" else ((X>18)&(X<47)&(Y>14)&(Y<44)&(light<77))
    for i in range(frames):
        a=raw.copy()
        flicker=.5+.5*np.sin(.48*X+.23*Y+i*2*np.pi/frames)
        red=107+91*flicker+np.clip(Y-25,0,16)*2
        a[:,:,:3]=np.where(inside[:,:,None],byte(np.dstack((red,red*(.32+.22*flicker),red*.12))),a[:,:,:3])
        sheet.paste(Image.fromarray(a),(0,i*64))
    return sheet


def plate(kind, size, tone, contrast=.72, rotation=0):
    tex=fitting(kind).rotate(rotation)
    light=lum(rgb(tex.resize(size,Image.Resampling.LANCZOS)))
    return rgba(np.asarray(tone)+(light-light.mean())[:,:,None]*contrast)


def hopper(name):
    color=(80,80,83)
    im=plate("iron",(64,64),color)
    d=ImageDraw.Draw(im)
    if name=="hopper_top":
        # The central 12 by 12 UV units are open when viewed from above.
        d.rectangle((8,8,55,55),fill=(0,0,0,0))
        d.rectangle((6,6,57,57),outline=(52,54,57))
        d.line(((1,61),(1,1),(61,1)),fill=(112,114,113))
        d.line(((62,2),(62,62),(2,62)),fill=(53,54,58))
        for x in (4,58):
            for y in (4,58):
                d.rectangle((x,y,x+1,y+1),fill=(46,45,47));d.point((x,y),fill=(135,132,125))
    elif name=="hopper_inside":
        im=plate("iron",(64,64),(64,65,69),.40);d=ImageDraw.Draw(im)
        d.polygon([(19,21),(43,21),(45,43),(19,45)],fill=(48,49,53))
        d.rectangle((25,25,38,38),fill=(35,37,39))
        for k in (28,32,36):d.line(((26,k),(37,k)),fill=(68,70,70))
        for a,b in [((2,2),(20,20)),((61,2),(44,20)),((2,61),(18,45)),((62,61),(45,45))]:
            d.line((a,b),fill=(83,85,85))
    else:
        for y in (3,18,41,58):
            d.line(((0,y),(63,y)),fill=(50,51,54));d.line(((0,y+1),(63,y+1)),fill=(99,99,98))
        for x in (8,50):
            d.ellipse((x,21,x+3,24),fill=(49,49,52));d.point((x+1,21),fill=(131,130,124))
    return im


def redstone(name):
    im=Image.new("RGBA",(64,64))
    if name.endswith("overlay"):
        return im
    d=ImageDraw.Draw(im)
    if name.endswith("dot"):
        points=[(20,33),(25,29),(26,25),(30,26),(33,23),(35,27),(40,28),(39,31),
                (44,34),(39,36),(40,39),(35,38),(33,43),(29,40),(25,40),(26,36)]
        d.polygon(points,fill=(163,157,153))
        grains=[(29,30),(34,29),(26,34),(32,34),(36,36),(30,38)]
    else:
        phase=0 if name.endswith("0") else 2.7
        center=np.rint(32+1.9*np.sin(np.arange(64)*2*np.pi/64)+
                       np.sin(np.arange(64)*6*np.pi/64+phase)*np.sin(np.arange(64)*np.pi/63)).astype(int)
        center[0]=center[-1]=32
        points=[(int(x),y) for y,x in enumerate(center)]
        d.line(points,fill=(139,134,134),width=6)
        d.line([(x-1,y) for x,y in points],fill=(189,185,179),width=2)
        grains=[(int(center[y])+dx,y) for y,dx in ((6,2),(11,-3),(21,1),(29,3),(37,-2),(46,1),(54,-3))]
    for x,y in grains:
        d.polygon([(x-1,y),(x+1,y-1),(x+2,y+1),(x,y+2)],fill=(211,205,197))
        d.point((x-1,y+1),fill=(110,100,100))
    return im


def lantern(name,ref):
    # Each vanilla flame frame uses fixed islands for the body, cap, feet and chain links.
    old=np.asarray(ref.convert("RGBA"))
    result=Image.new("RGBA",(ref.width*4,ref.height*4))
    warm=name=="lantern";soul=name=="soul_lantern"
    base=(76,75,79) if warm or soul else np.mean(old[0:2,1:5,:3],axis=(0,1))
    kind="iron" if warm or soul else "copper"
    glow=(250,162,53) if warm else (68,212,225) if soul else (120,204,169)
    for index in range(ref.height//16):
        f=Image.new("RGBA",(64,64));d=ImageDraw.Draw(f)
        f.paste(plate(kind,(16,8),base),(4,0))
        f.paste(plate(kind,(24,28),base),(0,8))
        f.paste(plate(kind,(24,24),base,.50),(0,36))
        d.rectangle((3,12,20,28),fill=(52,49,46))
        d.rectangle((4,13,19,27),fill=tuple(int(v*.76) for v in glow))
        d.polygon([(5,26),(6,18),(8,20),(11+index%2,14),(16,21-index%2),(18,18),(18,26)],fill=glow)
        peak=tuple(min(255,v+54) for v in glow)
        d.polygon([(8,26),(10,22),(12,18+index%2),(16,25),(15,27)],fill=peak)
        d.line(((2,10),(21,10)),fill=tuple(byte(np.array(base)+23)))
        d.line(((2,30),(21,30)),fill=tuple(byte(np.array(base)-17)))
        for y in (4,40):
            d.rounded_rectangle((44,y,55,y+7),radius=3,outline=tuple(byte(np.array(base)+24)),width=2)
            d.point((47,y),fill=tuple(byte(np.array(base)+49)))
        result.paste(f,(0,index*64))
    return result


def carapace(ref, particle=False):
    original=np.asarray(ref.convert("RGBA"))
    source=original if particle else original[16:24,16:32]
    tone=np.median(source[:,:,:3][source[:,:,3]>0],axis=0)
    if particle:
        return shell_face((64,64),tone,0,"top")
    whole=Image.new("RGBA",(256,256))
    for x in (16,32):
        whole.paste(shell_face((64,64),tone,x//16,"top"),(4*x,0))
        whole.paste(shell_face((64,64),tone,x//16+2,"bottom"),(4*x,112))
    for j in range(4):
        whole.paste(shell_face((64,48),tone,j,"lid"),(64*j,64))
        whole.paste(shell_face((64,32),tone,j,"base"),(64*j,176))
    # The mob head uses its dedicated 6-unit UV faces below the box atlas.
    for x,y,w,h in ((6,52,6,6),(12,52,6,6),*((x,58,6,6) for x in (0,6,12,18))):
        old=original[y:y+h,x:x+w,:3].astype(float)
        color=np.median(old.reshape(-1,3),axis=0)
        skin=plate("stone",(4*w,4*h),color,.22)
        if x==6 and y==58:
            d=ImageDraw.Draw(skin)
            for x0 in (4,15):
                d.rectangle((x0,9,x0+4,14),fill=(64,55,52));d.point((x0+1,10),fill=(232,228,166))
        whole.paste(skin,(4*x,4*y))
    # Respect every open UV island. The asymmetric cut line is redrawn at native resolution.
    mask=ref.getchannel("A").resize(whole.size,Image.Resampling.BICUBIC)
    mask=mask.point(lambda a:255 if a>=128 else 0)
    arr=np.array(whole);arr[:,:,3]=np.minimum(arr[:,:,3],np.asarray(mask));arr[arr[:,:,3]==0]=0
    return Image.fromarray(arr)


def shell_face(size,tone,index,part):
    w,h=size;im=plate("shell",size,tone,.70,90*(index%4));d=ImageDraw.Draw(im)
    col=lambda v:tuple(byte(tone+v))
    if part in ("top","bottom"):
        d.rounded_rectangle((1,1,w-2,h-2),radius=6,outline=col(-12),width=1)
        if part=="bottom":
            for i in (12,21):d.rounded_rectangle((i,i,w-i-1,h-i-1),radius=3,outline=col(-13),width=2)
    else:
        edge=h-6 if part=="lid" else 5
        line=[(0,edge),(8,edge-1),(17,edge-4),(26,edge-3),(35,edge),
              (43,edge+2),(51,edge+1),(59,edge-1),(63,edge)]
        d.line(line,fill=col(-20),width=2)
        d.line([(x,y-2) for x,y in line],fill=col(12))
        for x,y in ((9,edge-6),(38,edge-5),(53,edge-7)):
            d.line(((x,y),(x+3,y-2)),fill=col(-9))
    return im


def workshop_surface(group,name,ref):
    if group=="block":
        custom=station(name,ref)
        if custom is not None:return custom
        if name in HOPPERS:return hopper(name)
        if name in WIRE:return redstone(name)
        if name in LANTERNS:return lantern(name,ref)
        if name.endswith("shulker_box"):return carapace(ref,True)
        if name in STORAGE or "copper" in name or "quartz" in name or name=="dark_prismarine":
            return architecture(name,ref)
    if group=="entity" and (name=="shulker" or name.startswith("shulker_")):
        return carapace(ref)
    return None
