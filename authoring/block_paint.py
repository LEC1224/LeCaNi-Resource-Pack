"""Reconstruct secondary block faces from their color regions and native material studies."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from joinery import fitting
from materials import byte, lum, master, rgb, seed
from sprites import animation_grid, family_of
from timber import strips


@lru_cache(None)
def paint_sample(family):
    sources={"earth":"hearth_dirt","plant":"oak_leaf","fabric":"wool","ice":"packed_ice",
             "gem":"amethyst_block","food":"sand","paper":"concrete_powder"}
    if family=="wood":
        a=np.vstack([strips()[i][4:20,8:72] for i in (0,5,8,13)])
    else:
        im=master(sources[family]) if family in sources else fitting(
            {"metal":"iron","stone":"stone"}.get(family,"slate"))
        a=lum(rgb(im.resize((64,64),Image.Resampling.LANCZOS)))
    a=(a-a.mean())/max(3,a.std())
    detail=a-cv2.GaussianBlur(a,(0,0),1.35)
    return np.clip(.76*a+1.05*detail,-3,3)


def painted_frame(im, path):
    src=np.asarray(im.convert("RGBA")).astype(np.float32)
    alpha=src[:,:,3]/255
    h,w=alpha.shape
    if not alpha.any():
        return Image.new("RGBA",(4*w,4*h))
    family=family_of(path)
    phase=seed(path)
    yy,xx=np.indices((4*h,4*w),dtype=np.float32)
    sx=(xx.astype(int)+phase%64)%64;sy=(yy.astype(int)+phase//64%64)%64
    brush=paint_sample(family)[sy,sx]
    cross=paint_sample("stone")[(sy+19)%64,(sx+31)%64]
    # Follow each old color region at a sub-texel offset. Long boundaries retain their anchors.
    u=(xx+.5+.68*np.sin(yy*.23+phase%13)+.20*cross)/4-.5
    v=(yy+.5+.62*np.cos(xx*.21+phase%17)+.20*brush)/4-.5
    if any(part in path for part in ("rail","ladder","scaffolding","repeater","comparator")):
        u=(xx+.5)/4-.5
        v=(yy+.5)/4-.5
    border=cv2.BORDER_WRAP if alpha.min()==1 else cv2.BORDER_REPLICATE
    def sample(a):
        return cv2.remap(a,u.astype("float32"),v.astype("float32"),cv2.INTER_CUBIC,borderMode=border)
    density=sample(alpha)
    original=src[:,:,:3]
    pigment=sample(original*alpha[:,:,None])/np.maximum(.035,density)[:,:,None]
    pigment=np.clip(pigment,0,255)
    # Large color regions carry the motif. Native painted planes and short cut marks supply the local values.
    broad=cv2.GaussianBlur(pigment,(0,0),1.75)
    ink=pigment-broad
    base=broad+np.clip(ink,-24,24)*.52
    if family in ("wood","metal","stone"):
        woody=(base[:,:,0]>base[:,:,2]*1.36+8)&(base[:,:,1]>base[:,:,2]*1.14+4)
        brush=np.where(woody,paint_sample("wood")[sy,sx],paint_sample("metal" if family=="metal" else "stone")[sy,sx])
    strength={"wood":9.5,"metal":8.0,"stone":9.0,"earth":8.0,"gem":8.5,
              "plant":6.8,"fabric":6.0,"ice":4.8}.get(family,6.5)
    level=lum(base)
    change=(brush*.82+cross*.18)*strength*np.clip((level+5)/65,.18,1)
    # Discrete values yield clean clusters when inspected at the native game scale.
    target=np.round((level+change)/3)*3
    base+=(target-level)[:,:,None]
    if np.all((alpha==0)|(alpha==1)):
        opacity=np.where(density>=.50,255,0)
    else:
        opacity=byte(np.clip(density,0,1)*255)
    result=np.dstack((byte(base),byte(opacity)))
    result[result[:,:,3]==0]=0
    return Image.fromarray(result)


def paint_block(im,path,meta):
    frames=animation_grid(im,meta)
    if len(frames)==1:
        return painted_frame(im,path)
    whole=Image.new("RGBA",(im.width*4,im.height*4))
    for rect in frames:
        whole.paste(painted_frame(im.crop(rect),path),(rect[0]*4,rect[1]*4))
    return whole
