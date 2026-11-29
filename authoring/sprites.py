"""Reconstruct pixel silhouettes, then shade wood, mineral, cloth and organic surfaces."""
from functools import lru_cache
import re

import cv2
import numpy as np
from PIL import Image

from materials import byte, grain, lum, seed, surface, blur

cv2.setNumThreads(1)

def epx(a):
    """One topology-preserving Scale2x pass over RGBA pixels or palette indices."""
    p=np.pad(a,((1,1),(1,1),(0,0)),mode="edge")
    b,d,e,f,h=p[:-2,1:-1],p[1:-1,:-2],a,p[1:-1,2:],p[2:,1:-1]
    eq=lambda u,v:np.all(u==v,axis=2)
    allow=~eq(b,h)&~eq(d,f)
    out=np.empty((a.shape[0]*2,a.shape[1]*2,a.shape[2]),a.dtype)
    for iy,ix,u,v in [(0,0,d,b),(0,1,b,f),(1,0,d,h),(1,1,h,f)]:
        out[iy::2,ix::2]=np.where((allow&eq(u,v))[:,:,None],u,e)
    return out

def palette_scale(im):
    return Image.fromarray(epx(epx(np.array(im.convert("RGBA")))))

@lru_cache(None)
def brush(family):
    samples={"wood":"hearth_oak_planks","stone":"stone","fabric":"wool","plant":"oak_leaf",
             "earth":"dirt","ice":"packed_ice","skin":"terracotta","metal":"andesite","gem":"amethyst_block","food":"sand",
             "fur":"spruce_leaf","scales":"sculk","paper":"concrete_powder"}
    a=lum(surface(samples[family]))
    a=(a-blur(a,2.5))*.62+(a-a.mean())*.38
    a/=max(1.,a.std());return np.clip(a,-2.7,2.7)

def family_of(path):
    k=path.lower().rsplit(".",1)[0]
    if any(t in k for t in ("wool","carpet","bed/","banner","wool","leash","leather","elytra","wings","sheep","llama/decor","saddle","cloth","canvas","shulker")):return "fabric"
    if any(t in k for t in ("chest","table","door","sign","barrel","book","shelf","plank","fence","wood","hanging","stick","planks","boat","raft","bamboo","roots","beehive","campfire","ladder","jukebox","piston","lectern")):return "wood"
    if any(t in k for t in ("leaves","leaves","crop","flower","tulip","grass","bush","sapling","vine","fern","lily","orchid","cactus","wheat","melon","pumpkin","kelp","seagrass","petal","dripleaf","fungus","coral","propagule","sprouts","lichen","cane","blossom","nether_wart")):return "plant"
    if any(t in k for t in ("diamond","emerald","amethyst","quartz","lapis","prismarine","beacon","crystal","sea_lantern")):return "gem"
    if any(t in k for t in ("sword","axe","shovel","hoe","spear","helmet","boots","chestplate","leggings","armor","equipment","rail","anvil","chain","copper","iron","gold","bucket","shears","lantern","ingot","minecart","flint","bell","spyglass","shield","nugget")):return "metal"
    if any(t in k for t in ("fish","cod","salmon","guardian","dragon","turtle","nautilus","dolphin","squid","axolotl","frog","snake","phantom","ravager")):return "scales"
    if any(t in k for t in ("fox","rabbit","wolf","cow","horse","mooshroom","panda","cat/","ocelot","goat","camel","bear","llama","donkey","bat","hoglin","strider")):return "fur"
    if any(t in k for t in ("apple","stew","carrot","pork","beef","potato","beet","bread","stew","cookie","honey","egg","melon","pie","chicken","mutton","berries","cocoa","cake","meat","peach")):return "food"
    if any(t in k for t in ("ice","snow","water","frost","glass")):return "ice"
    if any(t in k for t in ("dirt","sand","gravel","mud","clay","podzol","soul","soil","farmland","terracotta")):return "earth"
    if "entity/" in k:return "skin"
    if any(t in k for t in ("gui/","paper","map/","map_","painting","mob_effect","particle","environment","font","misc")):return "paper"
    return "stone"

def raster(im,group,path,periodic=False):
    a=np.array(im.convert("RGBA"));h,w=a.shape[:2];dim=(4*w,4*h)
    # Hidden color must not leak into transparent icon edges or atlas UV islands.
    a[a[:,:,3]==0]=0
    shape=epx(epx(a))
    if group=="semantic":return Image.fromarray(shape)
    rgb=shape[:,:,:3].astype(np.float32)
    af=a[:,:,3].astype(np.float32)/255
    if periodic:
        extra=np.pad(a,((2,2),(2,2),(0,0)),mode="wrap")
        smooth=cv2.resize(extra[:,:,:3].astype(np.float32),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)[8:-8,8:-8]
    else:
        weights=np.maximum(.001,cv2.resize(af,dim,interpolation=cv2.INTER_LINEAR))
        premult=cv2.resize(a[:,:,:3].astype(np.float32)*af[:,:,None],dim,interpolation=cv2.INTER_LINEAR)
        smooth=premult/weights[:,:,None]
    weight={"block":.53,"item":.42,"entity":.39,"painting":.32,"gui":.14,"particle":.30}.get(group,.28)
    rgb=rgb*(1-weight)+smooth*weight
    f=family_of(path);amp={"block":5.0,"item":4.1,"entity":3.6,"painting":1.8,"gui":.65,"particle":1.1}.get(group,1.5)
    if "gui/" in path and ("icon" in path or "logo" in path):amp=.30
    stripped=re.sub(r"(_\d+|_on|_off|_lit|_pulling_\d+)(?=\.png$)","",path)
    phase=seed(stripped);yy=(np.arange(dim[1])+phase%64)%64;xx=(np.arange(dim[0])+(phase//64)%64)%64
    detail=brush(f)[np.ix_(yy,xx)]
    # Multi-material sprites preserve their color zones. Grain follows wood in handles and housings.
    if f in ("metal","gem","stone","wood") and group in ("block","item","entity"):
        wood=(rgb[:,:,0]>rgb[:,:,2]*1.42+10)&(rgb[:,:,1]>rgb[:,:,2]*1.14+5)
        detail=np.where(wood,brush("wood")[np.ix_(yy,xx)],detail)
    light=lum(rgb);local=cv2.GaussianBlur(light,(0,0),1.20)
    g=np.gradient(local,axis=0)*.55+np.gradient(local,axis=1)*.40
    relief=np.clip(g,-8,8)*({"block":.50,"item":.72,"entity":.48}.get(group,.20))
    # Thin highlights sit on the lit side of existing shapes. Very dark UV islands stay dark.
    change=(amp*detail+relief)*(np.minimum(light/38,.95))
    rgb+=change[:,:,None]
    if group in ("block","item","entity","painting"):
        warmth=(light/255)*(1-light/255)
        rgb[:,:,0]+=warmth*4;rgb[:,:,2]-=warmth*3
    out=np.dstack((byte(rgb),shape[:,:,3]));out[out[:,:,3]==0]=0
    return Image.fromarray(out)

def animation_grid(im,meta):
    if "animation" not in meta:return [(0,0,im.width,im.height)]
    a=meta["animation"]
    if "width" not in a and "height" not in a:w=h=min(im.size)
    else:w,h=a.get("width",im.width),a.get("height",im.height)
    if im.width%w or im.height%h:raise ValueError("Invalid frame layout "+str((im.size,w,h)))
    return [(x,y,x+w,y+h) for y in range(0,im.height,h) for x in range(0,im.width,w)]

def render_asset(im,group,path,meta):
    frames=animation_grid(im,meta)
    if len(frames)==1:return raster(im,group,path)
    out=Image.new("RGBA",(im.width*4,im.height*4))
    for rect in frames:
        frame=raster(im.crop(rect),group,path,periodic=group=="block" and any(t in path for t in ("water","lava","prismarine","magma")))
        out.paste(frame,(rect[0]*4,rect[1]*4))
    return out
