"""Draw complete doors on a 64 by 128 canvas so rails, hardware and glazing align."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from materials import HERE, WOODS, byte, lum, rgb, seed
from timber import board_tone, strips


METAL = ("iron","copper","exposed_copper","weathered_copper","oxidized_copper")
SPECIES = tuple(WOODS)+METAL


@lru_cache(None)
def fitting(name):
    order = ("carved","birch","iron","brass","copper","shell","slate","stone","redstone")
    i = order.index(name)
    im = Image.open(HERE/"masters/fittings/surfaces.png").convert("RGB")
    x, y = i%3*96, i//3*96
    return im.crop((x,y,x+96,y+96))


def color(tone, difference=0):
    return tuple(int(v) for v in byte(np.asarray(tone)+difference))+(255,)


class Joiner:
    def __init__(self, species, height, mat):
        self.wood = species
        self.metal = species in METAL
        if self.metal:
            ref = np.asarray(mat.reference(species+"_door_bottom"))
            visible = ref[(ref[:,:,3]==255),:3]
            self.tone = np.median(visible,axis=0)
        else:
            self.tone = board_tone(mat,species)
        self.image = Image.new("RGBA",(64,height),color(self.tone))
        self.pen = ImageDraw.Draw(self.image)
        self.index = 0

    def member(self, box, direction="vertical", step=0, bevel=True, carved=False):
        x,y,r,b = box
        w,h = r-x+1,b-y+1
        self.index += 1
        phase = seed(self.wood+str(self.index))
        if carved or self.metal:
            source = fitting("carved" if carved else "iron" if self.wood=="iron" else "copper")
            if self.metal:
                source=source.rotate((phase%4)*90)
            a=lum(rgb(source.resize((w,h),Image.Resampling.LANCZOS)))
            a=(a-np.mean(a))*(.70 if carved else .63)
        else:
            stripe=strips()[phase%16]
            yy,xx=np.indices((h,w))
            along,across = (yy,xx) if direction=="vertical" else (xx,yy)
            a=stripe[(across+(phase//64)%24)%24,(along+(phase//24)%96)%96]
            a=(a-a.mean())*(.70 if self.wood in ("birch","cherry") else 1.)
        material=a
        a=self.tone+step+material[:,:,None]*np.array([1.03,.94,.82])
        if self.wood in ("exposed_copper","weathered_copper"):
            # Verdigris collects on the darker facets; brighter ridges still show copper.
            age=.68 if self.wood=="weathered_copper" else .30
            oxide=np.clip((4-material)/15+age,0,1)[:,:,None]
            copper=np.array([167,101,71]) if age<.5 else np.array([135,113,78])
            green=np.array([91,143,116]) if age<.5 else np.array([86,148,121])
            a=.35*a+.65*(copper*(1-oxide)+green*oxide+material[:,:,None]+step)
        self.image.paste(Image.fromarray(byte(a)).convert("RGBA"),(x,y))
        if bevel:
            self.pen.line(((x,b),(x,y),(r,y)),fill=color(self.tone,step+16))
            self.pen.line(((r,y+1),(r,b),(x+1,b)),fill=color(self.tone,step-23))

    def panel(self, box, carved=False):
        x,y,r,b=box
        self.pen.rectangle(box,fill=color(self.tone,-36))
        self.member((x+2,y+2,r-2,b-2),step=-4,carved=carved)
        self.pen.line(((x+2,b-1),(r-1,b-1),(r-1,y+2)),fill=color(self.tone,11))

    def window(self, points):
        self.pen.polygon(points,fill=(0,0,0,0))
        self.pen.line(points+[points[0]],fill=color(self.tone,-38),width=2)
        # A warm cut rebate and two fine desaturated glints pick out the glass edge.
        x0=min(x for x,y in points); y0=min(y for x,y in points)
        x1=max(x for x,y in points); y1=max(y for x,y in points)
        if x1-x0>27 and y1-y0>20:
            self.pen.line(((x0+5,y0+3),(x0+11,y0+2)),fill=(165,182,178,178))
            self.pen.line(((x1-6,y1-2),(x1-3,y1-3)),fill=(158,175,172,170))

    def aperture(self,box,clip=2):
        x,y,r,b=box
        self.window([(x+clip,y),(r-clip,y),(r,y+clip),(r,b-clip),(r-clip,b),(x+clip,b),(x,b-clip),(x,y+clip)])

    def stud(self,x,y):
        self.pen.rectangle((x,y,x+1,y+1),fill=(53,47,42,255))
        self.pen.point((x,y),fill=(176,159,125,255))

    def strap(self,y,full=False):
        end=61 if full else 11
        self.pen.polygon([(1,y),(end-3,y),(end,y+2),(end-3,y+4),(1,y+4)],fill=(66,61,59,255))
        self.pen.line(((2,y),(end-3,y)),fill=(119,115,103,255))
        for x in ((3,17,45,58) if full else (3,7)):
            self.stud(x,y+1)

    def latch(self,y):
        # The hinges are left and the latch is right in the unmirrored game texture.
        self.pen.rounded_rectangle((52,y-4,58,y+7),radius=2,fill=(68,62,52,255),outline=(49,46,43,255))
        self.pen.line(((54,y-3),(56,y-3)),fill=(160,145,108,255))
        self.pen.line(((47,y+2),(55,y+2),(56,y+1)),fill=(42,38,37,255),width=3)
        self.pen.line(((47,y),(54,y)),fill=(159,148,123,255))
        self.pen.point((55,y+5),fill=(32,32,31,255))


def carcass(p,h):
    p.member((0,0,63,h-1),step=-8,bevel=False)
    for j,(lo,hi) in enumerate(((6,18),(19,30),(31,44),(45,57))):
        p.member((lo,4,hi,h-5),step=(-1,3,-3,1)[j])
    p.member((0,0,6,h-1));p.member((57,0,63,h-1))
    p.member((1,0,62,6),"horizontal",5);p.member((1,h-7,62,h-1),"horizontal")


def grille(p,box,nx,ny):
    x,y,r,b=box
    for j in range(ny):
        for i in range(nx):
            u=round(x+i*(r-x+3)/nx);v=round(y+j*(b-y+3)/ny)
            s=round(x+(i+1)*(r-x+3)/nx)-4;t=round(y+(j+1)*(b-y+3)/ny)-4
            p.aperture((u,v,s,t),1)


@lru_cache(None)
def door(wood, mat):
    p=Joiner(wood,128,mat);carcass(p,128)
    if wood=="oak":
        p.panel((9,69,54,116),carved=True)
        p.member((6,51,57,61),"horizontal",3)
        p.aperture((10,9,53,48),2)
    elif wood=="birch":
        p.panel((9,95,54,116));p.aperture((10,9,53,89),2)
    elif wood=="spruce" or wood=="pale_oak":
        for y in (11,58,107):p.strap(y,True)
    elif wood in ("iron","bamboo"):
        grille(p,(11,12,52,48),2,2 if wood=="iron" else 1)
        p.panel((9,68,54,117));p.member((7,54,56,62),"horizontal",4)
    elif wood.endswith("copper"):
        p.aperture((9,10,54,51))
        for start,end in (((10,11),(53,50)),((10,50),(53,11))):
            p.pen.line((start,end),fill=color(p.tone,-13),width=5)
            p.pen.line((start,end),fill=color(p.tone,13),width=2)
        p.panel((9,68,54,117))
        for x in (4,59):
            for y in (5,56,71,122):p.stud(x,y)
    elif wood in ("jungle","acacia"):
        if wood=="acacia":
            grille(p,(9,10,54,54),3,1);grille(p,(9,70,54,117),3,1)
        else:
            for x,top in ((11,28),(26,17),(41,28)):
                p.window([(x,49),(x,top+4),(x+5,top),(x+10,top+4),(x+10,49)])
            p.panel((10,69,53,116))
    elif wood=="cherry":
        for j in range(4):
            for i in range(3):
                x=16+i*15+(j%2)*3;y=16+j*11
                p.window([(x-4,y),(x,y-4),(x+4,y),(x,y+4)])
        p.panel((10,68,53,116),carved=True)
    else:
        p.panel((9,10,54,54),carved=wood in ("mangrove","warped"))
        p.panel((9,68,54,116),carved=wood in ("dark_oak","crimson"))
        if wood in ("warped","crimson"):
            for y in (20,32,82,94):
                p.pen.line(((15,y),(27,y+4),(45,y-1)),fill=color(p.tone,-18),width=2)
    if wood not in ("spruce","pale_oak"):
        for y in (19,104):p.strap(y)
    p.latch(61)
    return p.image


@lru_cache(None)
def trapdoor(wood, mat):
    p=Joiner(wood,64,mat);carcass(p,64)
    if wood in ("oak","iron","bamboo","cherry"):
        grille(p,(9,9,54,54),3 if wood in ("bamboo","cherry") else 2,3 if wood in ("bamboo","cherry") else 2)
    elif wood=="birch":p.aperture((9,9,54,54),2)
    elif wood in ("acacia","jungle"):grille(p,(10,10,53,53),3,2 if wood=="jungle" else 1)
    elif wood in ("spruce","pale_oak"):
        p.strap(10,True);p.strap(49,True)
    elif wood.endswith("copper"):
        p.aperture((10,10,53,53))
        for start,end in (((10,10),(53,53)),((10,53),(53,10))):
            p.pen.line((start,end),fill=color(p.tone,-15),width=7)
            p.pen.line((start,end),fill=color(p.tone,13),width=3)
    elif wood=="mangrove":
        p.panel((7,7,56,56),True);p.aperture((19,19,44,44),3)
    elif wood=="dark_oak":
        for x in (8,33):
            for y in (8,33):p.panel((x,y,x+22,y+22))
    else:
        for y in (9,25,41):p.panel((8,y,55,y+12))
    for x in (5,57):p.stud(x,3)
    return p.image


def joinery_asset(name, group, mat):
    for suffix in ("_door_top","_door_bottom","_trapdoor","_door"):
        if not name.endswith(suffix):continue
        wood=name[:-len(suffix)]
        if wood not in SPECIES:return None
        if group=="block":
            if suffix=="_trapdoor":return trapdoor(wood,mat)
            if suffix in ("_door_top","_door_bottom"):
                y=0 if suffix.endswith("top") else 64
                return door(wood,mat).crop((0,y,64,y+64))
        if group=="item" and suffix=="_door":
            out=Image.new("RGBA",(64,64))
            icon=door(wood,mat).resize((30,59),Image.Resampling.LANCZOS)
            out.paste(icon,(17,3))
            return out
    return None
