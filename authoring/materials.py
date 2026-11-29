"""Periodic 64-pixel materials, masonry bonds and biome-aware terrain."""
import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
N=64
Y,X=np.indices((N,N))
WOODS=("oak","spruce","birch","jungle","acacia","dark_oak","mangrove","cherry","pale_oak","bamboo","crimson","warped")
DYES=("white","orange","magenta","light_blue","yellow","lime","pink","gray","light_gray","cyan","purple","blue","brown","green","red","black")

def byte(a):return np.clip(np.rint(a),0,255).astype(np.uint8)
def rgb(im):return np.array(im.convert("RGB"),dtype=np.float32)
def lum(a):return a[:,:,0]*.299+a[:,:,1]*.587+a[:,:,2]*.114
def rgba(a,alpha=None):
    out=Image.fromarray(byte(a),"RGB").convert("RGBA")
    if alpha is not None:out.putalpha(Image.fromarray(byte(alpha)))
    return out
def seed(key):return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],"big")
def blur(a,sigma):
    pad=max(2,int(np.ceil(sigma*3)))
    tiled=cv2.copyMakeBorder(a,pad,pad,pad,pad,cv2.BORDER_WRAP)
    return cv2.GaussianBlur(tiled,(0,0),sigma)[pad:-pad,pad:-pad]
def grain(key,size=64):
    rng=np.random.RandomState(seed(key));return rng.normal(0,1,(size,size)).astype(np.float32)
def match_color(a,target,weight=1.0):
    mean=a.mean((0,1));ref=np.array(target,dtype=np.float32)
    return (a-mean)*(.88+.12*np.clip(ref.mean()/max(1,mean.mean()),.4,1.6))+mean*(1-weight)+ref*weight
def dye(a,color,contrast=.90):
    light=lum(a); light=(light-light.mean())/max(light.std(),3)
    col=np.array(color,dtype=np.float32)
    return col+light[:,:,None]*np.clip(col*.14+3,4,24)*contrast
def neutral(a,mean,contrast=1):
    l=lum(a);l=(l-l.mean())*contrast+mean
    return np.repeat(l[:,:,None],3,axis=2)
def smoothstep(v):
    v=np.clip(v,0,1);return v*v*(3-2*v)

def join_x(a):
    """Find a continuous low-error cut in a ten-pixel overlap of one repeating tile."""
    h,w=a.shape[:2];overlap=w-N
    if overlap<3:return a[:,:N].copy()
    err=np.mean((a[:,N+1:w-1]-a[:,1:overlap-1])**2,axis=2)
    back=np.zeros(err.shape,np.int16);cost=err[0].copy()
    for y in range(1,h):
        choices=np.vstack((np.r_[1e12,cost[:-1]]+2,cost,np.r_[cost[1:],1e12]+2))
        step=np.argmin(choices,axis=0)
        back[y]=np.arange(len(cost))+step-1
        cost=err[y]+np.min(choices,axis=0)
    best=int(np.argmin(cost));cut=np.empty(h,int)
    for y in range(h-1,-1,-1):
        cut[y]=best+1;best=back[y,best]
    out=a[:,:N].copy()
    for y,c in enumerate(cut):
        out[y,:c]=a[y,N:N+c];out[y,c]=(out[y,c]+a[y,N+c])*.5
    return out

def close_edges(a,x=True,y=True):
    """Match the boundary samples, tapering the small correction into their neighbours."""
    out=a.copy()
    for axis,enabled in [(1,x),(0,y)]:
        if not enabled:continue
        t=out.swapaxes(0,axis);delta=(t[-1]-t[0])*.5
        for i,w in enumerate((1.,.46,.12)):
            t[i]+=delta*w;t[-1-i]-=delta*w
    return out

@lru_cache(None)
def master(key):
    return Image.open(HERE/"masters"/(key+".png")).convert("RGB")
@lru_cache(None)
def surface(key,wrap_y=True):
    im=master(key);size=(74,74 if wrap_y else 64)
    a=rgb(im.resize(size,Image.Resampling.LANCZOS))
    a=join_x(a)
    if wrap_y:a=join_x(a.transpose(1,0,2)).transpose(1,0,2)
    a+=.21*(a-blur(a,.85))
    return close_edges(a,True,wrap_y)
def variants(a,tag,index):
    """Shift an irregular island of material inside a shared four-texel edge band."""
    rng=np.random.RandomState(seed(tag+str(index)))
    yy,xx=np.indices(a.shape[:2]);n=a.shape[0]
    dx,dy=rng.randint(12,50,2)
    # A minimum-error seam follows stones and leaves instead of cutting them at right angles.
    cand=np.roll(a,(dy,dx),(0,1))
    d=np.minimum.reduce([xx,yy,n-1-xx,n-1-yy]).astype(np.float32)
    wav=blur(grain(tag+str(index)),4.1)*24
    blend=smoothstep((d-4+wav)/8.)
    blend[d<=3]=0
    return a*(1-blend[:,:,None])+cand*blend[:,:,None]

def big_bond(stone,w,h):
    row=Y//h;xx=(X+(row%2)*(w//2)+w//5)%w;yy=Y%h
    nonedge=np.minimum.reduce([xx,w-1-xx,yy,h-1-yy])
    shade=np.zeros((64,64),np.float32)
    for r in range(64//h):
        for col in range(max(1,64//w)):
            mask=(row==r)&(((X+(r%2)*(w//2)+w//5)//w)%(64//w)==col)
            shade[mask]=((r*11+col*7)%13)-6
    field=stone.copy();field+=shade[:,:,None]
    relief=np.where((xx==0)|(yy==0),-32,np.where((xx==1)|(yy==1),14,np.where((xx==w-1)|(yy==h-1),-8,0)))
    if h>=24:
        relief=relief+np.where(((xx==2)|(yy==2))&(nonedge>=2),3,0)
    field+=relief[:,:,None]
    return field
def moss_on(a,tag,amount):
    moss=surface("moss_block")
    l=lum(a);ridge=blur(l,2.6)-l
    field=blur(grain(tag),3.3)*43+blur(grain(tag+"b"),1.4)*11
    alpha=np.clip((ridge*.56+field+amount)/12,0,1)*.88
    t=a*(1-alpha[:,:,None])+moss*alpha[:,:,None]
    return t
def split_stones(a,tag):
    rng=np.random.RandomState(seed(tag));m=np.zeros((64,64),np.uint8)
    for yy in (3,34):
        x=int(rng.randint(8,55));y=yy
        for _ in range(7):
            u=x+int(rng.randint(-4,5));v=y+int(rng.randint(1,5))
            cv2.line(m,(x,y),(u,v),180,1);x,y=u,v
    return a-(m.astype(np.float32)/255)[:,:,None]*42
def turf_sides(dirt,top,snow=False):
    boundary=8+2*np.sin(X*.19635)+1.6*np.sin(X*.49087+.3)+1.3*np.sin(X*.88357)
    boundary[:,0]=boundary[:,-1]=(boundary[:,0]+boundary[:,-1])/2
    alpha=np.clip((boundary-Y+1.0)*1.25,0,1)
    side=dirt.copy()
    side-=np.exp(-((Y-boundary-1.5)/2.6)**2)[:,:,None]*13
    dry=dye(top,[119,102,69],.85)
    side=side*(1-alpha[:,:,None])+dry*alpha[:,:,None]
    if snow:
        ice=surface("snow");return rgba(side*(1-alpha[:,:,None])+ice*alpha[:,:,None])
    return rgba(side),rgba(top,alpha*255)
def ore_face(ref,base_ref,mother,key):
    from details import facets
    o=np.array(ref.convert("RGB"),np.float32);b=np.array(base_ref.convert("RGB").resize(ref.size,Image.Resampling.NEAREST),np.float32)
    distance=np.max(np.abs(o-b),axis=2)
    mask=np.uint8(np.clip((distance-5)/17,0,1)*255)
    # Some ore sheets use a distinct rock drawing. Limit those masks to mineral-colored pixels.
    if (mask>80).mean()>.55:
        chrom=o.max(2)-o.min(2); bg=b.max(2)-b.min(2)
        l=lum(o);med=np.median(l)
        mask=byte(np.clip(np.maximum((chrom-np.median(bg)-12)/18,(np.abs(l-med)-23)/22),0,1)*255)
    wt=cv2.resize(mask,(64,64),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
    ore=cv2.resize(o,(64,64),interpolation=cv2.INTER_CUBIC)
    near=cv2.resize(o,(64,64),interpolation=cv2.INTER_NEAREST)
    ore=ore*.68+near*.32
    ore=facets(ore,wt,key)
    wt=smoothstep((wt-.19)/.65)
    relief=np.clip((wt-np.roll(wt,1,0))*23+(wt-np.roll(wt,1,1))*13,-18,22)
    ore+=relief[:,:,None]+(grain("ore-facets")*1.7)[:,:,None]
    rim=smoothstep(np.minimum.reduce([X,Y,63-X,63-Y])/3.)
    wt*=rim
    shadow=np.roll(wt,(1,1),(0,1))*(1-wt)*rim*11
    return rgba((mother-shadow[:,:,None])*(1-wt[:,:,None])+ore*wt[:,:,None])

DIRECT=set("stone andesite diorite granite deepslate deepslate_top tuff calcite dripstone_block dirt coarse_dirt gravel sand red_sand moss_block pale_moss_block mycelium_top cobblestone cobbled_deepslate blackstone sandstone sandstone_top red_sandstone bricks nether_bricks prismarine_bricks netherrack soul_sand soul_soil crimson_nylium warped_nylium basalt_side basalt_top end_stone obsidian mud packed_mud clay snow podzol_top brown_mushroom_block red_mushroom_block mushroom_stem packed_ice blue_ice sculk sponge amethyst_block".split())
STRUCTURED=set("bricks nether_bricks prismarine_bricks".split())
NATURAL_VARIANTS=set("stone andesite diorite granite deepslate tuff calcite dripstone_block dirt coarse_dirt gravel sand red_sand moss_block pale_moss_block grass_block cobblestone mossy_cobblestone cobbled_deepslate blackstone sandstone red_sandstone netherrack soul_sand soul_soil end_stone mud packed_mud clay snow_block podzol mycelium".split())

class Materials:
    def __init__(self,van,server):
        self.van=van;self.server=server;self.cache={}
    def reference(self,name,custom=True):
        rel="assets/minecraft/textures/block/"+name+".png"
        if custom and (self.server/rel).is_file():return Image.open(self.server/rel).convert("RGBA")
        return self.van.image(rel)
    def tone(self,key):
        a=np.array(self.reference(key).convert("RGB"));return a.mean((0,1))
    def tile(self,k):
        if k not in self.cache:self.cache[k]=self.make(k)
        return self.cache[k]
    def make(self,k):
        if k=="blackstone_top":
            top=surface("blackstone").transpose(1,0,2)
            return rgba(match_color(top,self.tone(k),.70))
        if k in ("stone_bricks","cracked_stone_bricks","mossy_stone_bricks"):
            from details import ashlar
            return ashlar(k,0,self)
        if k in DIRECT:
            a=surface(k,k not in STRUCTURED)
            strengths={"stone":.72,"deepslate":.78,"deepslate_top":.78,"cobblestone":.68,"sandstone":.42,"sandstone_top":.46,"gravel":.45}
            a=match_color(a,self.tone(k),strengths.get(k,.33))
            if k=="stone":a=neutral(a,float(np.mean(self.tone(k))),1.07)
            if k=="dirt":a=a*.78+match_color(surface("hearth_dirt"),self.tone(k),.55)*.22
            if k=="cobblestone":a=neutral(a,float(np.mean(self.tone(k)))+4,.88)
            if k in ("deepslate","deepslate_top"):
                a=(a-a.mean((0,1)))*.79+a.mean((0,1))
            return rgba(a)
        if k in ("grass_block_top","grass_block_side","grass_block_side_overlay","grass_block_snow"):
            top=neutral(surface("grass")*.74+surface("hearth_grass_block_top")*.26,166,1.10)
            if k=="grass_block_top":return rgba(top)
            if k=="grass_block_snow":return turf_sides(rgb(self.tile("dirt")),top,True)
            return turf_sides(rgb(self.tile("dirt")),top)[int(k.endswith("overlay"))]
        if k in ("mossy_cobblestone","stone_bricks","cracked_stone_bricks","mossy_stone_bricks","deepslate_tiles","cracked_deepslate_tiles","deepslate_bricks","cracked_deepslate_bricks","tuff_bricks","polished_blackstone_bricks","cracked_polished_blackstone_bricks","mud_bricks","end_stone_bricks"):
            if k=="mossy_cobblestone":return rgba(close_edges(moss_on(rgb(self.tile("cobblestone")),k,1.5)))
            family,w,h=("stone",64,32) if "stone_bricks" in k and "blackstone" not in k and "end_" not in k else ("deepslate",16,8) if "tiles" in k else ("deepslate",32,16) if "deepslate" in k else ("blackstone",32,16) if "blackstone" in k else ("packed_mud",32,16) if k=="mud_bricks" else ("end_stone",32,16) if k=="end_stone_bricks" else ("tuff",32,16)
            stone=match_color(rgb(self.tile(family)),self.tone(k),.55)
            a=big_bond(stone,w,h)
            if k.startswith("cracked"):a=split_stones(a,k)
            if k.startswith("mossy"):a=moss_on(a,k,1.8)
            return rgba(a)
        if k in ("sandstone_bottom","red_sandstone_top","red_sandstone_bottom","rooted_dirt","muddy_mangrove_roots_top"):
            base="sandstone_top" if "sandstone" in k else "coarse_dirt"
            return rgba(match_color(surface(base),self.tone(k),.92))
        for wood in WOODS:
            if k==wood+"_planks":
                if wood=="oak":
                    a=surface("hearth_oak_planks",False)
                    a=match_color(a,(np.array([173,125,66])+rgb(master("honey_oak_planks")).mean((0,1)))/2,.51)
                elif wood in ("crimson","warped"):a=match_color(surface("mangrove_planks",False),self.tone(k))
                else:a=match_color(surface(k,False),self.tone(k),.52)
                return rgba(a)
            if k in (wood+"_log",wood+"_log_top","stripped_"+wood+"_log","stripped_"+wood+"_log_top",wood+"_stem",wood+"_stem_top","stripped_"+wood+"_stem","stripped_"+wood+"_stem_top"):
                if k.endswith("_top"):a=rgb(master("hearth_oak_log_top" if wood in ("oak","dark_oak","mangrove","crimson") else "honey_oak_log_top"));a=match_color(a,self.tone(k),.77)
                elif k.startswith("stripped_"):
                    a=surface("hearth_oak_log").copy();a=blur(a,1.2)*.55+a*.45;a=dye(a,self.tone(k),.60)
                elif wood=="oak":a=match_color(surface("hearth_oak_log"),self.tone(k),.52)
                elif wood in ("crimson","warped"):return None
                else:a=match_color(surface(wood+"_log"),self.tone(k),.48)
                return rgba(a)
        if k.endswith("_leaves"):
            wood=k[:-7];name=wood+"_leaf"
            if not (HERE/"masters"/(name+".png")).is_file():return None
            a=surface(name);l=lum(a);threshold=np.percentile(l,17 if wood=="spruce" else 23)
            alpha=np.where(l>=threshold,255,0)
            if wood=="cherry":out=match_color(a,self.tone(k),.30)
            elif wood=="pale_oak":out=match_color(a,[133,145,120],.5)
            else:out=neutral(a,148,1.45)
            return rgba(out,alpha)
        for kind,base in (("_wool","wool"),("_concrete_powder","concrete_powder"),("_concrete","concrete"),("_terracotta","terracotta")):
            if k.endswith(kind) and k[:-len(kind)] in DYES:return rgba(dye(surface(base),self.tone(k),.83))
        if k=="terracotta":return rgba(match_color(surface("terracotta"),self.tone(k),.75))
        if k in ("ice","frosted_ice_0"):
            ref=np.array(self.reference(k));a=match_color(surface("ice"),ref[:,:,:3].mean((0,1)),.55)
            alpha=cv2.resize(ref[:,:,3],(64,64),interpolation=cv2.INTER_CUBIC)
            return rgba(a,close_edges(alpha.astype(np.float32)[:,:,None])[:,:,0])
        if k.startswith("polished_") and k[9:] in ("granite","diorite","andesite","tuff","blackstone","deepslate"):
            a=rgb(self.tile(k[9:]));a=blur(a,.8)*.55+a*.45;a=match_color(a,self.tone(k),.75)
            a+=np.where((X==0)|(Y==0),6,np.where((X==63)|(Y==63),-8,0))[:,:,None]
            return rgba(a)
        if k.endswith("_ore") and k not in ("nether_quartz_ore","nether_gold_ore"):
            parent="deepslate" if k.startswith("deepslate_") else "stone"
            return ore_face(self.reference(k),self.reference(parent),rgb(self.tile(parent)),k.split("_")[-2])
        if k in ("nether_quartz_ore","nether_gold_ore"):return ore_face(self.reference(k),self.reference("netherrack"),rgb(self.tile("netherrack")),k.split("_")[-2])
        return None
