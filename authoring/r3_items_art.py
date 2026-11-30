"""Inventory artwork. Mechanical frames share one case; field materials follow each object's surface."""
import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from materials import seed
from sprites import brush, epx, family_of

HERE = Path(__file__).resolve().parent
MASTERS = HERE / "masters" / "r3_items"
APPROVED = {
    "server inventory illustration", "illustrated material-tier equipment or resource",
    "native two-block joinery and cutout artwork", "server legacy asset on current UV layout",
}
# Lookups and interface symbols use precisely positioned imagery.
SYMBOLS = {"barrier", "light", "structure_void", "debug_stick", "filled_map_markings", "firework_star_overlay"}


def material(name):
    if name.endswith("_spawn_egg") or name.endswith("_egg") or name == "egg":
        return "skin"
    if "pottery_sherd" in name or name in ("flower_pot", "brick", "resin_brick", "nether_brick"):
        return "earth"
    if "bundle" in name or "harness" in name or "leather" in name or name in ("saddle", "rabbit_hide"):
        return "fabric"
    if "template" in name or "shard" in name or "crystals" in name:
        return "gem"
    if name.startswith("music_disc_"):
        return "stone"
    if any(n in name for n in ("book", "paper", "map", "banner_pattern")):
        return "paper"
    if any(n in name for n in ("bow", "fishing_rod", "stick", "boat", "sign")):
        return "wood"
    if name in ("potion", "potion_overlay", "glass_bottle", "splash_potion", "lingering_potion") or name.endswith("_bottle"):
        return "ice"
    if name.endswith("_dye") or name in ("sugar", "gunpowder", "bone_meal", "redstone"):
        return "earth"
    if name.endswith("_candle") or name == "candle":
        return "skin"
    if name in {"chicken", "rabbit", "mutton", "porkchop", "beef", "baked_potato", "wheat", "wheat_seeds"}:
        return "food"
    return family_of("item/" + name)


def art_key(name):
    # Geometric pattern and light stay stationary when the player changes draw stage.
    return re.sub(r"_pulling_[0-9]+$|_cast$|_standby$|_firework$|_arrow$|_overlay$|_open_(front|back)$", "", name)


@lru_cache(None)
def sample_brush(kind):
    return brush(kind).astype(np.float32)


def paint_regions(im, name):
    """Re-ink the source's colored islands on a fine grid and model each material at 64px."""
    a = np.asarray(im.convert("RGBA"))
    h, w = a.shape[:2]
    yy, xx = np.indices((h * 4, w * 4), dtype=np.float32)
    kind = material(name)
    phase = seed(art_key(name)) % 4096
    mx = (xx + .5) * .25 - .5
    my = (yy + .5) * .25 - .5
    # The irregular path of the brush breaks the original four-pixel alignment.
    dx = .17 * np.sin(.17 * yy + .22 * np.sin(xx * .13) + phase) + .075 * np.cos(.29 * xx + yy * .19)
    dy = .15 * np.cos(.15 * xx + .25 * np.sin(yy * .13) + phase) + .080 * np.sin(.23 * yy - xx * .17)
    uv_sheet = name == "spyglass_model"
    if not uv_sheet:
        mx, my = mx + dx, my + dy

    def trace(value):
        return cv2.remap(value.astype(np.float32), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    valid = a[:, :, 3] > 0
    if not valid.any():
        return Image.new("RGBA", (w * 4, h * 4))
    palette, labels = np.unique(a.reshape(-1, 4), axis=0, return_inverse=True)
    labels = labels.reshape(h, w)
    # Slots contain small indexed motifs, each color is reconstructed independently.
    # A thin mixed-color fringe softens the steps without blurring across a whole highlight.
    strength = np.full(mx.shape, -1., np.float32)
    second = strength.copy()
    winner = np.zeros(mx.shape, dtype=np.int32)
    runner_up = winner.copy()
    for i, swatch in enumerate(palette):
        if swatch[3] == 0:
            continue
        coverage = trace(labels == i)
        replace = coverage > strength
        also = (coverage > second) & ~replace
        runner_up = np.where(replace, winner, np.where(also, i, runner_up))
        second = np.where(replace, strength, np.where(also, coverage, second))
        winner = np.where(replace, i, winner)
        strength = np.maximum(strength, coverage)
    blend = np.clip((.51 - (strength - second)) * .75, 0, .45)[:, :, None]
    rgb = palette[winner, :3] * (1 - blend) + palette[runner_up, :3] * blend
    alpha = np.where(trace(a[:, :, 3].astype(np.float32) / 255) >= .50, 255, 0).astype(np.uint8)
    # UVs and overlays must stay registered with game or runtime-paletted geometry.
    if uv_sheet or name.endswith("_overlay") or any(t in name for t in ("helmet", "boots", "leggings", "chestplate", "_armor", "_spear_in_hand")):
        alpha = epx(epx(a))[:, :, 3]
    tone = np.einsum("ijk,k->ij", rgb, [.27, .55, .18]).astype(np.float32)
    mask = alpha >= 128
    dist = cv2.distanceTransform(np.pad(mask.astype("uint8"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    normal_y, normal_x = np.gradient(np.minimum(dist, {"gem": 3.5, "metal": 3.0, "paper": 1.5}.get(kind, 4.5)))
    bevel = np.clip(.74 * normal_x + .90 * normal_y, -1.6, 1.6)
    ix = (xx.astype(int) + phase) % 64
    iy = (yy.astype(int) + phase // 64) % 64
    grain = sample_brush(kind)[iy, ix]
    amount = {"metal": 5.8, "gem": 5.3, "paper": 2.2, "skin": 3.3, "wood": 5.6, "food": 4.0}.get(kind, 4.4)
    # Add localized facets in the existing paint passages, suppress strokes on fine black lines.
    sy, sx = np.gradient(cv2.GaussianBlur(tone, (0, 0), 1.3))
    marks = (np.clip(sx * .8 + sy * .65, -6, 6) + amount * grain + 8 * bevel)
    rgb += (marks * np.clip(tone / 55, .15, 1.))[:, :, None]
    rgb[:, :, 0] += 1.2
    rgb[:, :, 2] -= 1.0
    out = np.dstack((np.clip(rgb, 0, 255).astype(np.uint8), alpha))
    out[alpha == 0] = 0
    return Image.fromarray(out)


def canvas():
    im = Image.new("RGBA", (64, 64))
    return im, ImageDraw.Draw(im)


def compass(name, frame):
    im, d = canvas()
    deep = name.startswith("recovery_")
    dark, body, edge = (("#112428", "#345154", "#82a8a5") if deep else ("#24292a", "#5a6060", "#b8b6a8"))
    d.ellipse((2, 15, 61, 53), fill=dark)
    d.ellipse((3, 14, 60, 50), fill=body)
    d.ellipse((3, 12, 60, 46), fill=edge)
    d.ellipse((6, 14, 57, 44), fill=dark)
    d.ellipse((8, 15, 55, 42), fill=("#1f383b" if deep else "#343b3b"))
    d.arc((5, 17, 58, 50), 25, 132, fill=("#539391" if deep else "#848583"), width=2)
    d.arc((5, 13, 57, 45), 207, 267, fill=("#b0d7c5" if deep else "#e2dbc4"))
    for i in range(16):
        t = math.pi * i / 8.
        x, y = 31.5 + 21.5 * math.cos(t), 29. + 11.8 * math.sin(t)
        r = 3 if i % 4 == 0 else 1.3
        d.line((round(x-r*math.cos(t)), round(y-.6*r*math.sin(t)), round(x), round(y)), fill=("#74958e" if deep else "#9b9781"))
    # Vanilla frame 0 points down, 8 left, 16 up and 24 right.
    a = math.pi / 2 + 2 * math.pi * frame / 32
    vx, vy = math.cos(a), math.sin(a)
    def pt(l, side):
        return (round(31.5 + l*vx - side*vy), round(28.8 + .64*(l*vy + side*vx)))
    d.polygon([pt(-18,0),pt(0,-3.6),pt(0,3.6)], fill="#afb3ac")
    red, light = ("#278f9e", "#67e0dc") if deep else ("#a23c35", "#df6b4a")
    d.polygon([pt(20,0),pt(0,-3.6),pt(0,3.6)], fill=red)
    d.polygon([pt(20,0),pt(0,-3.6),pt(0,0)], fill=light)
    d.ellipse((30,27,33,30),fill="#d9c895")
    return im


def clock(frame):
    im, d = canvas()
    d.ellipse((5, 1, 58, 62), fill="#58371f")
    d.ellipse((5, 0, 57, 57), fill="#ad762d")
    d.ellipse((7, 1, 55, 54), fill="#e4b35a")
    d.ellipse((10, 4, 53, 51), fill="#6d4e33")
    yy, xx = np.indices((64,64))
    cx, cy = 31.5, 32
    dx, dy = xx-cx, (yy-cy)/1.06
    disk = ((dx/20)**2+(dy/22)**2 <= 1) & (yy < 35)
    a = math.pi*2*frame/64
    # Half a rotating celestial disc is visible through the brass horizon gate.
    sky = -dy*np.cos(a) + dx*np.sin(a)
    colors = np.where((sky>0)[:,:,None], np.array([77,119,172]), np.array([38,41,62]))
    arr = np.array(im); arr[disk,:3] = colors[disk]
    im=Image.fromarray(arr); d=ImageDraw.Draw(im)
    for direction,ink in ((1,"#f5d277"),(-1,"#d4d2af")):
        x=round(cx+direction*14*math.sin(a)); y=round(cy-direction*15*math.cos(a))
        mask=Image.new("L", im.size); md=ImageDraw.Draw(mask)
        md.ellipse((x-3,y-3,x+3,y+3),fill=255)
        if direction==-1:md.ellipse((x-1,y-5,x+5,y+1),fill=0)
        im.paste(ink, (0,0,64,64), Image.fromarray(np.where(disk,np.array(mask),0).astype("uint8")))
    d=ImageDraw.Draw(im)
    d.line((12,35,51,35),fill="#c3984a",width=2)
    d.arc((9,3,54,52),190,265,fill="#fae3a4",width=2)
    d.arc((11,15,52,52),34,145,fill="#865a2d",width=2)
    for x,y in [(18,41),(23,45),(31,46),(40,44),(45,40)]:
        d.line((x,y,x,y+2),fill="#70532c")
    return im


def finish_wood(im):
    a=np.array(im)
    color=a[:,:,:3].astype(np.float32)
    wood=(color[:,:,0]>color[:,:,2]*1.30)&(a[:,:,3]>127)
    y,x=np.indices(wood.shape)
    grain=sample_brush("wood")[(y//2+x//2)%64,(x-y)%64]
    color+=np.where(wood,grain*3.,0)[:,:,None]
    a[:,:,:3]=np.clip(color,0,255)
    return Image.fromarray(a)


def shaft(name):
    tier=name.split("_",1)[0]
    colors={"iron":("#666a6a","#b8b7ab","#efe7ce"),"stone":("#534f48","#88867c","#bcb9a5"),
            "diamond":("#277e83","#59bdb9","#b2ecdc"),"golden":("#86662c","#d6ae51","#f7e7a1"),
            "copper":("#834c35","#c28564","#e9ac84"),"netherite":("#443d49","#716572","#aca0a1"),
            "wooden":("#65432b","#9f754c","#c7a16c")}
    shadow,mid,light=colors[tier]
    im=Image.new("RGBA",(128,128));d=ImageDraw.Draw(im)
    d.line((19,19,124,124),fill="#553c28",width=6)
    d.line((20,18,125,123),fill="#aa8050",width=3)
    d.line((29,27,67,65),fill="#d2a26a")
    d.line((74,74,94,94),fill="#804e37",width=7)
    for n in range(75,94,4):
        d.line((n+2,n-2,n-1,n+2),fill="#bb8960",width=2)
    d.polygon([(0,0),(12,5),(24,16),(25,21),(20,25),(15,23),(5,12)],fill=shadow)
    d.polygon([(1,1),(13,7),(23,17),(23,20),(18,20),(8,11)],fill=mid)
    d.polygon([(1,1),(10,7),(21,19),(18,18)],fill=light)
    d.line((18,24,24,18),fill=shadow,width=3)
    d.line((22,26,26,22),fill=mid,width=3)
    d.line((121,125,125,121),fill=shadow,width=4)
    d.line((123,126,126,123),fill=mid,width=2)
    return finish_wood(im)


def fishing(name):
    im,d=canvas()
    d.line([(4,59),(14,48),(30,31),(44,16),(55,5)],fill="#513a2b",width=5)
    d.line([(5,58),(16,46),(32,29),(46,15),(55,5)],fill="#a87e4a",width=2)
    d.line((7,59,18,47),fill="#674939",width=5)
    for i in (7,10,13,16):
        d.line((i,61-i+5,i+3,62-i+5),fill="#bd9873",width=1)
    d.line((28,32,31,34),fill="#b4aa92",width=2)
    d.line((42,17,45,19),fill="#9a9c92",width=2)
    d.point((54,5),fill="#bdc4b3")
    if name!="fishing_rod_cast":
        d.line([(55,6),(57,18),(57,35),(55,43)],fill="#a2a89b",width=1)
        if name=="fishing_rod":
            d.line([(55,43),(54,47),(51,49),(48,48),(47,44)],fill="#d1cfb9",width=2)
        elif name=="carrot_on_a_stick":
            crop=study("carrot")
            crop=crop.crop(crop.getbbox()).resize((18,18),Image.Resampling.LANCZOS)
            im.alpha_composite(crop,(43,38))
        else:
            d.line((52,42,54,52),fill="#ad774a",width=4)
            d.polygon([(43,44),(45,40),(51,37),(56,38),(61,43),(57,46),(50,44)],fill="#337e78")
            d.line((46,41,51,39,55,40),fill="#77b2a2",width=2)
            d.point((54,43),fill="#ba815e")
    return finish_wood(im)


def archery(name):
    im,d=canvas()
    def line(points, width, color):
        d.line(points,fill=color,width=width,joint="curve")
    if name.startswith("crossbow"):
        stage = 3 if name.endswith(("arrow","firework","2")) else 2 if name.endswith("1") else 1 if name.endswith("0") else 0
        left,right=(5,55),(55,5)
        nock=[(29,29),(34,34),(41,41),(48,48)][stage]
        line([left,nock,right],2,"#b9b7a7")
        line([(22,20),(28,22),(57,51),(51,57),(22,28),(19,23)],7,"#583b29")
        line([(22,21),(27,24),(53,51)],5,"#a57946")
        line([(25,22),(34,30),(51,49)],2,"#c49b66")
        line([(28,30),(31,33),(34,30),(31,27)],3,"#828586")
        pts=[left,(9,39),(16,27),(20,20),(28,15),(39,9),right]
        line(pts,5,"#4b3628");line([(x,y-1) for x,y in pts],3,"#917045")
        line([(10,38),(15,28),(21,21),(31,14),(41,10)],1,"#d1a567")
        d.ellipse((18,18,23,23),fill="#a5a196")
        if name.endswith("arrow"):
            line([(9,8),(42,41)],2,"#d5ad6b");d.polygon([(5,4),(13,6),(8,12)],fill="#dedfd3")
        if name.endswith("firework"):
            line([(11,11),(43,43)],2,"#c9a577")
            with Image.open(HERE/"masters/items/firework_rocket.png") as rocket:
                can=rocket.convert("RGBA")
            can=can.crop(can.getbbox()).resize((7,17),Image.Resampling.LANCZOS)
            can=can.rotate(42,Image.Resampling.BICUBIC,expand=True)
            im.alpha_composite(can,(3,3))
    else:
        stage=0 if name=="bow" else int(name[-1])+1
        left=(6+stage*2,58);right=(57,6+stage*2)
        pts=[left,(9+stage,45),(15+stage,32),(22,23),(32,15+stage),(46,9+stage),right]
        nock=[(31,32),(36,37),(43,44),(50,51)][stage]
        line([left,nock,right],2,"#aeaa92")
        line(pts,5,"#533b28");line([(x-1,y-1) for x,y in pts],3,"#9e7b48")
        line([(12+stage,40),(16+stage,32),(22,24),(32,16+stage),(41,12+stage)],1,"#d3af72")
        line([(19,27),(27,19)],5,"#665447")
        for i in (0,3,6):line([(18+i,26-i),(21+i,29-i)],1,"#d3c4a6")
        if stage:
            line([(6,6),nock],2,"#c49d5c")
            d.polygon([(3,3),(13,6),(7,12)],fill="#d8dbd3")
            d.line((4,4,9,8),fill="#f0ebd9")
            d.line((nock[0]-4,nock[1]-1,nock[0],nock[1]+1),fill="#b5a58b",width=2)
    return finish_wood(im)


@lru_cache(None)
def study(name):
    with Image.open(MASTERS/(name+".png")) as im:
        return im.convert("RGBA")


def metal_armour(name, raw):
    tier, piece = name.split("_",1)
    source=np.array(study(piece+"_study"))
    outline=epx(epx(np.asarray(raw.convert("RGBA"))))[:,:,3]
    # Fit the illustrated panel onto each registered original scan line, including
    # gaps for the face and between legs, so every runtime trim still lands.
    target=np.zeros((64,64,4),np.uint8)
    sy=np.where((source[:,:,3]>127).any(axis=1))[0]
    ty=np.where((outline>127).any(axis=1))[0]
    for ordinal,y in enumerate(ty):
        row=source[sy[round(ordinal*(len(sy)-1)/max(1,len(ty)-1))]]
        xx=np.flatnonzero(row[:,3]>127)
        tx=np.flatnonzero(outline[y]>127)
        lookup=np.rint(np.linspace(0,len(xx)-1,len(tx))).astype(int)
        target[y,tx]=row[xx[lookup]]
    rgb=target[:,:,:3].astype(np.float32)
    light=rgb @ np.float32([.29,.53,.18])
    mask=outline>127
    chroma={"copper":(169,99,70),"diamond":(54,166,170),"golden":(204,157,65),
            "netherite":(75,65,80),"iron":(161,156,146)}[tier]
    tint=np.array(chroma)+(light-np.median(light[mask]))[:,:,None]*np.array([.9,.92,1.])
    target[:,:,:3]=np.clip(tint,0,255).astype(np.uint8)
    target[:,:,3]=outline
    target[~mask]=0
    return Image.fromarray(target)


def boat(name, raw):
    source=study("oak_boat")
    a=np.array(source)
    original=np.asarray(raw.convert("RGBA"))
    valid=original[:,:,3]>127
    color=np.median(original[:,:,:3][valid],axis=0)
    if name.startswith("oak_"):
        color=np.array([123,89,56])
    light=a[:,:,:3] @ np.array([.29,.53,.18])
    base=np.median(light[a[:,:,3]>0])
    a[:,:,:3]=np.clip(color[None,None,:]+(light-base)[:,:,None]*np.array([1.,.88,.75]),0,255)
    a[a[:,:,3]==0]=0
    im=Image.fromarray(a)
    if "_chest_boat" in name:
        d=ImageDraw.Draw(im)
        d.polygon([(19,26),(33,20),(46,25),(32,32)],fill="#ad8651")
        d.polygon([(19,26),(32,32),(32,42),(19,35)],fill="#765135")
        d.polygon([(32,32),(46,25),(46,36),(32,42)],fill="#5f452e")
        d.line([(20,29),(32,35),(45,29)],fill="#423b32",width=2)
        d.rectangle((37,31,38,34),fill="#c3ae77")
    return im


def bucket(name):
    im=study("bucket").copy()
    if name=="bucket":
        return im
    d=ImageDraw.Draw(im)
    fluid=name[:-7]
    base,shade,glint={
        "lava":("#db773a","#a94b30","#f6b94e"),
        "milk":("#d7d4bc","#a6afa6","#f5ead0"),
        "powder_snow":("#c3d6d8","#92adb6","#edf1dd"),
    }.get(fluid,("#527e97","#355e76","#8cb5bd"))
    d.ellipse((12,8,51,22),fill=shade)
    d.ellipse((14,9,49,20),fill=base)
    d.arc((15,11,44,20),10,114,fill=glint)
    d.line((18,13,22,12,28,12),fill=glint)
    if fluid in {"cod","salmon"}:
        fish=study(fluid)
        fish=fish.crop(fish.getbbox()).resize((26,18),Image.Resampling.LANCZOS)
        im.alpha_composite(fish,(22,3))
    elif fluid=="pufferfish":
        d.polygon([(17,16),(15,12),(20,11),(18,6),(24,8),(27,4),(30,7),(35,5),(36,9),(40,9),(38,14),(41,16),(35,18),(24,19)],fill="#aa7b45")
        d.ellipse((19,8,37,18),fill="#ceae68");d.point((24,12),fill="#382e29")
    elif fluid=="tropical_fish":
        d.polygon([(20,13),(25,8),(33,8),(37,12),(43,8),(41,16),(36,15),(29,18),(23,17)],fill="#b88158")
        d.line((27,9,26,16),fill="#ded5a6",width=3);d.line((33,10,31,16),fill="#e3d5a7",width=2)
        d.point((23,12),fill="#322e29")
    elif fluid=="axolotl":
        d.ellipse((20,8,38,17),fill="#c99292");d.ellipse((19,8,29,14),fill="#e7b7ac")
        for x in (18,29):
            d.line((x,11,x-3,7,x-1,5),fill="#ae6069",width=2)
        d.point((22,10),fill="#373331");d.line((35,12,40,10,42,7),fill="#b47981",width=2)
    elif fluid=="tadpole":
        d.ellipse((21,10,28,15),fill="#694f38");d.line((27,13,33,14,37,12),fill="#8c7451",width=2)
    return im


def vessel(name):
    master=study("glass_bottle")
    a=np.array(master)
    y,x=np.indices((64,64))
    alpha=a[:,:,3]!=0
    dist=cv2.distanceTransform(alpha.astype("uint8"),cv2.DIST_L2,5)
    liquid=(y>=38+.35*np.sin(x*.18)) & (y<57) & (dist>2)
    light=a[:,:,:3] @ np.array([.29,.53,.18])
    highlight=light>np.percentile(light[liquid],94)
    dye=np.clip(163+(light-120)*.54+np.where(y==39,24,0),94,235)
    if name=="potion_overlay":
        result=np.zeros_like(a)
        result[:,:,:3]=dye[:,:,None]
        result[:,:,3]=liquid*255
        result[~liquid]=0
        return Image.fromarray(result)
    if name in {"potion","splash_potion","lingering_potion"}:
        a[liquid&~highlight]=0
    else:
        tone={"experience_bottle":(143,180,88),"dragon_breath":(186,119,180),
              "honey_bottle":(206,145,57),"ominous_bottle":(85,111,110)}[name]
        a[liquid,:3]=np.clip(np.array(tone)+(dye[liquid,None]-180)*.69,0,255)
    im=Image.fromarray(a)
    if name=="splash_potion":
        # A shifted, bent upper neck identifies the throwable bottle in inventory.
        top=im.crop((0,0,64,31));im.paste((0,0,0,0),(0,0,64,31))
        for row in range(31):
            shift=round(max(0,30-row)*.32)
            im.paste(top.crop((0,row,64-shift,row+1)),(shift,row))
    if name=="lingering_potion":
        d=ImageDraw.Draw(im);d.ellipse((24,20,43,26),outline="#a7aca9",width=2)
        d.line((26,15,24,12,24,8),fill="#aa8571",width=3)
    if name=="ominous_bottle":
        d=ImageDraw.Draw(im);d.ellipse((29,41,39,49),fill="#afbbb2")
        d.rectangle((31,46,37,51),fill="#afbbb2");d.point((31,44),fill="#4e666a");d.point((36,44),fill="#4e666a")
    return im


def art(name, raw, previous):
    if previous in APPROVED:
        return None, previous
    path=MASTERS/(name+".png")
    if path.exists():
        return Image.open(path).convert("RGBA"), "original 64px inventory illustration"
    if re.fullmatch(r"(copper|diamond|golden|iron|netherite)_(helmet|chestplate|leggings|boots)",name):
        return metal_armour(name,raw),"original forged armour fitted to registered trim silhouette"
    if name.endswith("_boat"):
        return boat(name,raw),"original clinker boat in species timber"
    if name.endswith("_bucket"):
        return bucket(name),"illustrated iron bucket with distinct contents"
    if name in {"potion","potion_overlay","splash_potion","lingering_potion","honey_bottle","experience_bottle","dragon_breath","ominous_bottle"}:
        return vessel(name),"illustrated bottle and registered liquid"
    dial=re.fullmatch(r"(clock|compass|recovery_compass)_(\d+)",name)
    if dial:
        family,frame=dial.groups()
        return (clock(int(frame)) if family=="clock" else compass(family,int(frame))), "engraved instrument case and moving dial"
    if name=="bow" or name.startswith(("bow_pulling_", "crossbow_")):
        return archery(name), "carved flexible limbs, binding, string and load state"
    if name.endswith("_spear_in_hand"):
        return shaft(name),"long carved shaft, bound grip and material-specific bevelled head"
    if name in {"fishing_rod","fishing_rod_cast","carrot_on_a_stick","warped_fungus_on_a_stick"}:
        return fishing(name),"carved tackle, binding, hook and cast state"
    if name in SYMBOLS or re.fullmatch(r"light_\d+",name):
        return None, "registered interface symbol"
    return paint_regions(raw,name), "native "+material(name)+" contours and material shading"
