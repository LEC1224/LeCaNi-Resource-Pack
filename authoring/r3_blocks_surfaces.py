"""Native 64-texel construction materials, mineral inclusions and field plants."""
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from materials import DYES, HERE, X, Y, blur, byte, close_edges, lum, rgb, seed, surface


BONDS = {
    # Clay, nether clinker, sandstone, carved stone and mosaic use distinct unit sizes.
    "bricks": ("bricks", 27, 13, "clay"),
    "nether_bricks": ("nether_bricks", 24, 13, "clinker"),
    "red_nether_bricks": ("nether_bricks", 24, 13, "clinker"),
    "cracked_nether_bricks": ("nether_bricks", 24, 13, "cracked"),
    "resin_bricks": ("terracotta", 27, 13, "resin"),
    "end_stone_bricks": ("end_stone", 34, 16, "ashlar"),
    "mud_bricks": ("packed_mud", 32, 16, "adobe"),
    "tuff_bricks": ("tuff", 32, 16, "ashlar"),
    "polished_blackstone_bricks": ("blackstone", 32, 16, "ashlar"),
    "cracked_polished_blackstone_bricks": ("blackstone", 32, 16, "cracked"),
    "prismarine_bricks": ("prismarine_bricks", 24, 16, "marine"),
}
ORESHOST = {
    **{prefix + mineral + "_ore": host
       for prefix, host in (("", "stone"), ("deepslate_", "deepslate"))
       for mineral in ("coal", "iron", "copper", "gold", "redstone", "emerald", "lapis", "diamond")},
    "nether_gold_ore": "netherrack", "nether_quartz_ore": "netherrack",
}
CORALS = {prefix + coral + "_coral_block" for prefix in ("", "dead_")
          for coral in ("brain", "bubble", "tube", "horn", "fire")}
RAW = {"raw_copper_block", "raw_iron_block", "raw_gold_block"}
DYED = {color + "_" + kind: kind for color in DYES
        for kind in ("wool", "concrete_powder", "terracotta")}
DYED["terracotta"] = "terracotta"
GRASSES = {"short_grass", "short_dry_grass", "tall_dry_grass", "fern"}
CROP = re.compile(r"(wheat|carrots|potatoes|beetroots)_stage(\d)$")


def pigment(ref):
    return rgb(ref).mean((0, 1))


def random_for(name, index):
    return np.random.RandomState(seed("r3-" + name + "-" + str(index)))


def lightstudy(key):
    s = lum(surface(key))
    return (s - s.mean()) / max(2., s.std())


def mix_rim(a, anchor, width=5):
    distance = np.minimum.reduce((X, Y, 63-X, 63-Y))
    t = np.clip(distance / width, 0, 1)
    t = (t*t*(3-2*t))[:, :, None]
    return a*t + anchor*(1-t)


def rotational_rim(a):
    """One lightly textured edge profile accepts either sign of a quarter turn."""
    rim = np.stack((a[0], a[-1], a[:, 0], a[:, -1])).mean(0)
    rim = (rim + rim[::-1]) / 2
    out = a.copy()
    for i, weight in enumerate((1, .49, .13)):
        for line in (out[i], out[-1-i], out[:, i], out[:, -1-i]):
            line[:] = line*(1-weight) + rim*weight
    out[0] = out[-1] = out[:, 0] = out[:, -1] = rim
    return out


def textile(kind, name, index, ref):
    r = random_for(name, index)
    tone = pigment(ref)
    donor = np.roll(lightstudy(kind), r.randint(0,64,2), (0,1))
    dust = r.normal(size=(64,64)).astype("float32")
    if kind == "wool":
        # Paired yarns interlace. Occasional attached fibres follow the local ply.
        warp = np.cos((X + .48*np.sin(Y*.23)) * np.pi/2)
        weft = np.cos((Y + .40*np.sin(X*.18)) * np.pi/2)
        crossing = (X//4 + Y//4) % 2
        value = 2.6*np.where(crossing, warp + weft*.27, weft + warp*.27) + 2.7*donor
        for _ in range(42):
            x,y = r.randint(2,59,2)
            dx,dy = (r.randint(2,5),1) if crossing[y,x] else (1,r.randint(2,5))
            cv2.line(value,(x,y),(x+dx,y+dy),float(value[y,x]+r.uniform(2.2,6)),1)
    elif kind == "concrete_powder":
        value = donor*3.1 + dust*1.4
        for _ in range(126):
            x,y = r.randint(0,63,2)
            thickness = int(r.choice((1,1,1,2)))
            value[y:y+thickness,x:x+r.randint(1,4)] += r.uniform(-8,8)
    else:
        # Trowelled clay and sparse mica inclusions survive at native size.
        slip = np.roll(lightstudy("clay"), r.randint(0,64,2), (0,1))
        value = donor*2.7 + slip*1.8 + dust*.60
        for _ in range(16):
            x,y = r.randint(2,60,2)
            value[y,x:x+2] += r.uniform(-6,5)
    return tone + value[:,:,None]*np.clip((tone+55)/140,.38,1.2)


def brickwork(name, index, ref):
    donor, nominal, target_height, finish = BONDS[name]
    r = random_for(name, index)
    tone = pigment(ref)
    # Each course closes exactly in 64 pixels, including across the outward UV seam.
    heights = [13,12,14,12,13] if target_height == 13 else [16]*4
    if finish == "marine":
        heights = [16]*4
    out = np.empty((64,64,3), np.float32)
    mineral = lightstudy(donor)
    # Bricks/nether masters contain their own mortar; sample fine mineral breakup only.
    if donor in ("bricks","nether_bricks","prismarine_bricks"):
        mineral = lightstudy({"bricks":"terracotta","nether_bricks":"netherrack","prismarine_bricks":"calcite"}[donor])
    y0 = 0
    for row,h in enumerate(heights):
        n = 2 if nominal>=30 else 3
        cuts = [0] + [int(round(k*64/n)+r.randint(-3,4)) for k in range(1,n)] + [64]
        shift = (row%2)*(64//(2*n)) + int(r.randint(-2,3))
        for x0,x1 in zip(cuts,cuts[1:]):
            w=x1-x0
            dx,dy=r.randint(0,64,2)
            yy,xx=np.indices((h,w))
            field=mineral[(dy+yy)%64,(dx+xx)%64]
            amp=4 if finish=="resin" else 5.3 if finish=="marine" else 7
            kiln=r.uniform(-7,7)*np.array([1.45,.74,.42]) if finish in ("clay","clinker","adobe") else 0
            plane=tone + kiln + r.uniform(-6,6) + field[:,:,None]*amp
            if finish in ("adobe","ashlar","clinker"):
                plane += (r.normal(0,1,(h,w))*.85)[:,:,None]
            dark=np.clip(tone*.24+9,10,40)
            plane[0]-=dark
            plane[-1]-=dark*.35
            plane[:,0]-=dark
            plane[1,1:-1]+=4.5
            plane[2:-1,1]+=3.2
            if finish in ("clay","adobe"):
                mortar=tone*.48+np.array([109,101,89])*.52
                plane[0]=mortar+field[0,:,None]*2
                plane[:,0]=mortar+field[:,0,None]*2
            if finish in ("clay","adobe","marine"):
                for cy,cx in ((1,1),(h-1,w-1)):
                    if r.random_sample()<.61:
                        plane[cy,cx]-=dark*.56
            for _ in range(1 if finish=="resin" else 3):
                xx0=r.randint(2,w-2)
                plane[1,xx0:xx0+r.randint(1,4)] -= dark*.36
            if finish=="cracked" and r.random_sample()<.6:
                x=r.randint(3,w-4)
                for y in range(r.randint(0,3),r.randint(h//2,h-1)):
                    x=int(np.clip(x+r.choice((-1,0,0,1)),1,w-2))
                    plane[y,x]-=dark*.82
            out[y0:y0+h,(np.arange(x0,x1)+shift)%64]=plane
        y0+=h
    return out


def ore(name, index, host):
    """Set discrete cut inclusions into the actual corresponding host variant."""
    key = name.split("_")[-2]
    r = random_for(name,index)
    gem = Image.open(HERE/"masters/inclusions"/(key+".png")).convert("RGBA")
    result = Image.fromarray(byte(host)).convert("RGBA")
    # Stratified positions avoid both a dotted grid and one oversized cluster.
    cells = r.permutation(9)[:r.randint(4,7)]
    for cell in cells:
        x=5+int(cell%3)*18+r.randint(0,7)
        y=5+int(cell//3)*18+r.randint(0,7)
        w = int(r.randint(6,13)); h=int(r.randint(5,11))
        if key in ("lapis","redstone"):
            w += 2
        stamp = gem.resize((w,h),Image.Resampling.LANCZOS)
        if r.randint(2):
            stamp=stamp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        stamp=stamp.rotate(int(r.randint(-28,29)),Image.Resampling.BICUBIC,expand=True)
        x=min(x,61-stamp.width); y=min(y,61-stamp.height)
        shade=Image.new("RGBA",stamp.size,(29,25,25))
        shade.putalpha(stamp.getchannel("A").point(lambda v:int(v*.64)))
        result.alpha_composite(shade,(x+1,y+1))
        result.alpha_composite(stamp,(x,y))
    return rgb(result)


def whole_clasts(name, index, ref):
    """Mineral stockpiles have nested angular facets; coral has living cups or ridges."""
    r=random_for(name[5:] if name.startswith("dead_") else name,index)
    tone=pigment(ref); raw=name in RAW
    spacing=12 if raw else 8
    centers=[]
    for j in range(0,64,spacing):
        for i in range(0,64,spacing):
            centers.append(((i+r.randint(0,spacing))%64,(j+r.randint(0,spacing))%64))
    dist=[]
    for x,y in centers:
        dx=np.abs(X-x);dy=np.abs(Y-y)
        dx=np.minimum(dx,64-dx);dy=np.minimum(dy,64-dy)
        dist.append(np.hypot(dx*1.05,dy*.92))
    dist=np.asarray(dist)
    cell=dist.argmin(0);nearest=np.partition(dist,1,axis=0)[:2]
    interior=nearest[1]-nearest[0]
    pattern=np.roll(lightstudy("calcite" if raw else "clay"),r.randint(0,64,2),(0,1))
    if raw:
        metal=name.split("_")[1]
        # Use the actual raw-metal pigments for whole facets, including teal copper oxide.
        swatch=rgb(ref).reshape(-1,3)
        pigments=swatch[r.randint(0,len(swatch),len(centers))]
        centers=np.asarray(centers)
        dx=(X-centers[cell,0]+32)%64-32
        dy=(Y-centers[cell,1]+32)%64-32
        planes=np.floor((-.66*dx-.81*dy+pattern*1.8)/2)*2
        rim=np.where(interior<1.25,-13,np.where(interior<2.5,-5,1))
        a=tone*.24+.76*pigments[cell]+(planes+rim+pattern*3.1)[:,:,None]
        gem=Image.open(HERE/"masters/inclusions"/(metal+".png")).convert("RGBA")
        fine=lum(rgb(gem.resize((64,64),Image.Resampling.LANCZOS)))
        flake=(fine-blur(fine,1.05))*np.clip(interior/2,0,1)
        return a+np.clip(flake,-16,16)[:,:,None]*.37
    elif "brain" in name:
        # Grow irregular meanders from separate islands on a periodic reaction-diffusion field.
        a=np.ones((64,64),np.float32)
        b=np.zeros_like(a)
        for _ in range(48):
            xx,yy=r.randint(0,64,2)
            b[yy:yy+3,xx:xx+3]=r.uniform(.5,.9)
        def lap(mat):
            return (np.roll(mat,1,0)+np.roll(mat,-1,0)+np.roll(mat,1,1)+np.roll(mat,-1,1))*.25-mat
        for _ in range(430):
            reaction=a*b*b
            a+=.81*lap(a)-reaction+.050*(1-a)
            b+=.38*lap(b)+reaction-.108*b
        ridge=(b-b.mean())/max(.01,b.std())
        value=ridge*9+(np.roll(ridge,1,0)-ridge)*7+pattern*2
    elif "fire" in name or "horn" in name:
        value=np.clip(interior*2.4,0,15)-4 + pattern*4 + np.where(interior<1,-9,0)
    else:
        rings=np.exp(-((nearest[0]-2.6)/1.2)**2)*13
        value=rings-np.exp(-(nearest[0]/1.6)**2)*16+pattern*3
    return tone+(value+r.normal(0,1.3,(64,64)))[:,:,None]*np.clip((tone+68)/121,.68,1.25)


def cord(p):
    return tuple(int(round(v)) for v in p)


def sampled_curve(start, center, tip):
    a,b,c=np.array(start),np.array(center),np.array(tip)
    return [cord((1-t)**2*a+2*t*(1-t)*b+t*t*c) for t in np.linspace(0,1,13)]


def plant(name,index,ref):
    crop=CROP.fullmatch(name)
    species=crop[1] if crop else name
    stage=int(crop[2]) if crop else 0
    r=random_for(species,index)
    img=Image.new("RGBA",(64,64));pen=ImageDraw.Draw(img)
    source=np.asarray(ref.convert("RGBA"))
    visible=source[:,:,:3][source[:,:,3]>128]
    # Tinted grass and fern must retain a neutral substrate for the biome multiplier.
    if species in ("fern","short_grass"):
        pigments=np.repeat(np.percentile(lum(visible.reshape(-1,1,3)),[24,57,85])[:,None],3,1)
    else:
        if species in ("carrots","potatoes","beetroots"):
            leaves=visible[(visible[:,1].astype(float)>visible[:,0].astype(float)*1.07)&
                           (visible[:,1].astype(float)>visible[:,2].astype(float)*1.13)]
            if len(leaves)>8:
                visible=leaves
        order=visible@np.array([.30,.58,.12])
        pigments=np.array([np.median(visible[(order>=np.percentile(order,lo))&(order<=np.percentile(order,hi))],axis=0)
                           for lo,hi in ((8,34),(40,70),(76,96))])
    def color(t,offset=0):
        return tuple(byte(pigments[t]+offset))+(255,)
    def blade(root,tip,width,side):
        x0,y0=root;x1,y1=tip
        mid=((x0+x1)*.5+side*width,(y0+y1)*.5-2)
        line=sampled_curve(root,mid,tip)
        wider=[(x+int(round(np.sin(j*np.pi/12)*width)),y) for j,(x,y) in enumerate(line)]
        pen.polygon(line+wider[::-1],fill=color(1,r.uniform(-5,4)))
        pen.line(wider,fill=color(0,2))
        pen.line(line[3:10],fill=color(2,-5))
        pen.point(tip,fill=color(1,3))
    if crop:
        max_stage=7 if species=="wheat" else 3
        growth=stage/max_stage
        if species!="wheat":
            for j in range(4):
                x=int(7+j*16+r.randint(-3,4))
                h=(5+growth*22)*r.uniform(.78,1.15)
                for k in range(3 if stage<2 else 5):
                    theta=-1.+2*k/(2 if stage<2 else 4)+r.uniform(-.13,.13)
                    height=h*(1-abs(theta)*.46)*r.uniform(.7,1.1)
                    tip=cord((x+theta*(6+15*growth),62-height))
                    points=sampled_curve((x,63),((x+tip[0])/2,tip[1]),tip)
                    pen.line(points,fill=color(1),width=1)
                    if species=="carrots":
                        for t in (3,5,7,9,11):
                            xx,yy=points[t];length=int(1+growth*3*(1-t/16))
                            for sign in (-1,1):
                                pen.line((xx,yy,xx+sign*length,yy-length),fill=color(1+(t+j)%2))
                    elif species=="potatoes":
                        for t in (5,8,11):
                            xx,yy=points[t]
                            for sign in (-1,1):
                                w=1+int(growth*(4-t/6))
                                blade((xx,yy),(xx+sign*(w+2),yy-w-2),w,sign)
                    else:
                        blade(points[2],tip,1+growth*(3+1.5*(k%2)),np.sign(theta))
                        if stage>1:pen.line(points[2:9],fill=(112,58,56,255))
                if stage==3:
                    earthy={"beetroots":(109,48,56,255),"carrots":(174,100,47,255),"potatoes":(157,128,79,255)}[species]
                    pen.ellipse((x-2,61,x+2,65),fill=earthy)
            return img
        for j in range(8):
            x=int(5+j*(53/7)+r.randint(-3,4))
            height=(9+growth*(42 if species=="wheat" else 28))*r.uniform(.73,1.1)
            stemtop=(x+r.randint(-4,5),int(62-height));root=(x,63)
            pen.line((root,stemtop),fill=color(1),width=2)
            pen.line((root,(stemtop[0],stemtop[1]+1)),fill=color(0,3))
            for k,side in enumerate((-1,1)):
                base=(x,60-int(k*growth*10))
                tip=(int(x+side*(6+growth*r.uniform(5,10))),int(61-height*(.63+k*.19)))
                blade(base,tip,2 if species=="wheat" else 2.5+growth,side)
            if species=="wheat" and stage>=3:
                for k in range(2+int(growth*4)):
                    bx,by=stemtop[0],stemtop[1]+k
                    side=-1 if k%2 else 1
                    pen.line((bx,by,bx+side*2,by-2),fill=color(2),width=2)
                    if stage>=5:pen.point((bx+side*3,by-3),fill=color(1,2))
    elif species=="fern":
        for j in range(9):
            root=(30+r.randint(-6,7),63)
            tx=int(4+(j/8)*55+r.randint(-2,3));ty=int(10+abs(j-4)*5+r.randint(-3,4))
            curve=sampled_curve(root,((root[0]+tx)/2,ty+2),(tx,ty))
            pen.line(curve,fill=color(0),width=2)
            for n in range(2,12):
                x,y=curve[n];length=(np.sin(n*np.pi/13)*5+1)
                for sign in (-1,1):
                    tip=(int(x+sign*length),int(y-2-length*.34))
                    pen.polygon(((x,y),(tip[0],tip[1]),(x,y-3)),fill=color((j+n)%2+1,-5))
    else:
        blade_count=23 if species=="tall_dry_grass" else 17
        max_height={"short_grass":47,"short_dry_grass":35,"tall_dry_grass":59}[species]
        positions=sorted(r.uniform(6,58,blade_count),key=lambda x:-abs(x-32))
        for x in positions:
            x=int(x);height=max_height*r.uniform(.35,1)
            tip=(int(np.clip(x+(x-32)*.25+r.uniform(-7,7),1,62)),int(62-height))
            blade((x,63),tip,r.uniform(1.2,2.7),np.sign(tip[0]-x))
    return img


FLOWERS = set(("allium azure_bluet blue_orchid cornflower dandelion lily_of_the_valley "
               "oxeye_daisy poppy torchflower wither_rose cactus_flower eyeblossom "
               "open_eyeblossom closed_eyeblossom red_tulip orange_tulip white_tulip pink_tulip "
               "lilac_top lilac_bottom rose_bush_top rose_bush_bottom peony_top peony_bottom "
               "sunflower_top sunflower_bottom sunflower_back sunflower_front").split())


def decoration(name):
    if name.endswith("_glazed_terracotta"):
        return "fired enamel"
    if name.startswith("chiseled_") and not any(s in name for s in ("bookshelf","copper")):
        return "tool-cut stone"
    if name in FLOWERS or name.endswith("_sapling"):
        return "petals and leaflets"
    return None


def decorated(name, treatment, ref):
    s=np.asarray(ref.convert("RGBA"),dtype="float32")
    u=(X.astype("float32")+.5)/4-.5
    v=(Y.astype("float32")+.5)/4-.5
    # Subtexel cuts follow the hand-painted study; no jitter at a registered UV seam.
    phase=seed(name)%64
    brush=np.roll(lightstudy("clay"),(phase,phase//2),(0,1))
    d=np.clip(np.minimum.reduce((X,Y,63-X,63-Y))/4,0,1)
    u+=(.17*d*brush).astype("float32")
    v+=(.14*d*np.roll(brush,19,0)).astype("float32")
    def sample(field):
        return cv2.remap(field,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    if treatment=="petals and leaflets":
        a=s[:,:,3]/255;density=np.clip(sample(a),0,1)
        paint=np.clip(sample(s[:,:,:3]*a[:,:,None])/np.maximum(.07,density[:,:,None]),0,255)
        mask=density>.47
        boundary=cv2.distanceTransform(mask.astype("uint8"),cv2.DIST_L2,3)
        levels=lum(paint)
        # Form individual teardrop leaflets inside the green canopy, preserving flower heads.
        foliage=mask&(paint[:,:,1]>=paint[:,:,0]*.89)&(paint[:,:,1]>paint[:,:,2]*1.10+4)
        r=random_for(name,0)
        vein=np.zeros((64,64),np.float32)
        for y,x in r.randint(2,62,(135,2)):
            if not foliage[y,x] or boundary[y,x]<2.1:
                continue
            side=r.choice((-1,1));w=r.randint(2,5)
            cv2.fillConvexPoly(vein,np.array(((x,y+1),(x+side*w,y-1),(x+side*(w+1),y-3)),np.int32),5.)
            cv2.line(vein,(x,y),(x+side*w,y-2),9.,1)
        variation=vein*foliage + brush*np.where(foliage,2.6,1.3)
        variation+=np.where((boundary>0)&(boundary<1.55),-6,0)
        paint+=variation[:,:,None]*np.clip((levels+20)/100,.35,1.2)[:,:,None]
        alpha=np.clip((density-.28)/.45,0,1)
        return Image.fromarray(np.dstack((byte(paint),byte(alpha*255))),"RGBA")
    illustration=np.clip(sample(s[:,:,:3]),0,255)
    if treatment=="fired enamel":
        # The registration of the motifs on the four rotated tile edges is part of the design.
        substrate=lightstudy("terracotta")
        crack=blur(np.roll(substrate,14,1),.8)
        change=substrate*3.0+np.where((crack>.68)&(crack<.79),-4,0)
        glossy=np.clip(lum(illustration)-blur(lum(illustration),1.1),-15,15)*.25
        return Image.fromarray(byte(illustration+(change+glossy)[:,:,None]))
    plate=next((s for s in ("blackstone","tuff","deepslate","red_sandstone","sandstone","end_stone") if s in name),"stone")
    if "quartz" in name:plate="calcite"
    if "resin" in name:plate="terracotta"
    if "nether" in name:plate="netherrack"
    material=np.roll(lightstudy(plate),(phase,phase//2),(0,1))
    motif=lum(illustration)
    normal=np.clip((motif-np.roll(motif,1,0))*.52+(motif-np.roll(motif,1,1))*.30,-16,16)
    normal[[0,-1]]=0;normal[:,[0,-1]]=0
    value=(motif-motif.mean())*.69+normal+material*4.4
    return Image.fromarray(byte(.82*pigment(ref)+.18*illustration+value[:,:,None]))
