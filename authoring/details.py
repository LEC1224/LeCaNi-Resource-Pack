"""Native masonry faces, faceted ore inclusions, and workshop and tool master studies."""
from pathlib import Path
import io
import zipfile
import cv2
import numpy as np
from PIL import Image

from materials import HERE, Y, X, byte, rgb, rgba, lum, match_color, moss_on, split_stones
from prepare_masters import square_cell,inventory_slot

WORKSHOP=("crafting_table_top","crafting_table_front","crafting_table_side","furnace_front","furnace_front_on","furnace_side","bookshelf","barrel_side","barrel_top")
STANDARD=("stone_sword","stone_pickaxe","stone_axe","stone_shovel","stone_hoe","iron_spear","diamond","iron_ingot","gold_ingot")
MINERALS=("diamond","iron","coal","redstone","copper","emerald","lapis","gold","quartz")
TIERS={"wooden":(141,106,60),"stone":(121,120,118),"copper":(191,109,75),"iron":(193,192,192),"golden":(239,193,45),"diamond":(45,195,181),"netherite":(77,59,75)}
D=HERE/"masters"
def prepare(plates,jar):
    for k in ("ashlar","inclusions","workshop","standard"):(D/k).mkdir(exist_ok=True)
    ash=Image.open(plates/"ashlar.png").convert("RGB")
    for i in range(8):
        x=i%2;y=i//2
        rect=(round(x*ash.width/2),round(y*ash.height/4),round((x+1)*ash.width/2),round((y+1)*ash.height/4))
        ash.crop(rect).resize((64,32),Image.Resampling.LANCZOS).save(D/"ashlar"/(str(i)+".png"))
    z=zipfile.ZipFile(jar)
    for group,names in (("minerals",MINERALS),("workshop",WORKSHOP),("standard",STANDARD)):
        art=Image.open(plates/(group+".png")).convert("RGBA")
        for i,k in enumerate(names):
            cell=square_cell(art,i)
            if group=="workshop":
                cell=cell.crop((2,2,cell.width-2,cell.height-2))
                cell.convert("RGB").resize((64,64),Image.Resampling.LANCZOS).save(D/group/(k+".png"))
            elif group=="standard":
                source=Image.open(io.BytesIO(z.read("assets/minecraft/textures/item/"+k+".png")))
                inventory_slot(cell,source).save(D/group/(k+".png"))
            else:
                b=cell.getchannel("A").point(lambda v:255 if v>105 else 0).getbbox()
                cell.crop(b).resize((64,48),Image.Resampling.LANCZOS).save(D/"inclusions"/(k+".png"))

def ashlar(kind,index,mat):
    slabs=[]
    for j in range(2):
        a=rgb(Image.open(D/"ashlar"/(str(index*2+j)+".png")))
        a=match_color(a,mat.tone("stone_bricks"),.68)
        # A thin recessed joint and the existing bevel define a full-size stone.
        a[0]=a[0]*.62;a[-1]*=.83;a[:,0]*=.70;a[:,-1]*=.86
        a[1]+=3;a[:,1]+=3
        slabs.append(np.roll(a,0 if j==0 else 32,axis=1))
    a=np.vstack(slabs)
    if index:
        anchor=rgb(ashlar("stone_bricks",0,mat))
        distance=np.minimum(X,63-X);factor=np.clip((distance-3)/10,0,1)[:,:,None]
        a=anchor*(1-factor)+a*factor
    if kind=="cracked_stone_bricks":a=split_stones(a,kind+str(index))
    if kind=="mossy_stone_bricks":a=moss_on(a,kind+str(index),2.0)
    if index and kind!="stone_bricks":
        anchor=rgb(ashlar(kind,0,mat));a[:,:3]=anchor[:,:3];a[:,-3:]=anchor[:,-3:]
    return rgba(a)

def workshop(k):
    if k not in WORKSHOP:return None
    a=rgb(Image.open(D/"workshop"/(k+".png")))
    if k=="furnace_front_on":
        cold=rgb(Image.open(D/"workshop/furnace_front.png"))
        flame=(a[:,:,0]>a[:,:,2]*1.42)&(Y>39)
        a=np.where(flame[:,:,None],a,cold)
    return rgba(a)

def standard_tool(k):
    if k in STANDARD:return Image.open(D/"standard"/(k+".png")).convert("RGBA")
    if "_" not in k:return None
    tier,tool=k.split("_",1)
    if tier not in TIERS or tool not in ("pickaxe","sword","axe","shovel","hoe","spear"):return None
    name="iron_spear" if tool=="spear" else "stone_"+tool
    im=Image.open(D/"standard"/(name+".png")).convert("RGBA");arr=np.array(im);a=arr[:,:,:3].astype(np.float32)
    mask=(a[:,:,2]>a[:,:,0]*.69)&(arr[:,:,3]>0)
    val=lum(a);v=val[mask]
    t=np.array(TIERS[tier],np.float32)
    shade=(val-np.mean(v))/max(12,v.std())
    metal=t+shade[:,:,None]*np.minimum(48,t*.22+8)
    a[mask]=metal[mask]
    return rgba(a,arr[:,:,3])

def facets(ore,weight,key):
    mask=(weight>.49).astype(np.uint8)
    _,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
    stone=Image.open(D/"inclusions"/(key+".png")).convert("RGBA")
    out=ore.copy()
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<2:continue
        s=stone.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if i%2 else stone
        b=np.array(s.resize((w,h),Image.Resampling.LANCZOS),np.float32)
        alpha=b[:,:,3]/255
        yy,xx=np.where(lab[y:y+h,x:x+w]==i)
        blend=.74*alpha[yy,xx,None]
        out[y+yy,x+xx]=ore[y+yy,x+xx]*(1-blend)+b[yy,xx,:3]*blend
    return out

if __name__=="__main__":
    import sys
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
