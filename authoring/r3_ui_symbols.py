"""Native map cartography, recipe emblems and the three discovery-toast illustrations."""
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from server import TEX


INK = (45,38,33)


def map_mark(source, name):
    out = Image.new("RGBA",(32,32))
    d = ImageDraw.Draw(out)
    colors = [c[:3] for c, n in Counter(source.getdata()).most_common() if c[3] and max(c[:3])>16]
    if name.endswith("_banner"):
        dye=colors[0] if colors else (42,38,36)
        lighten=lambda c: tuple(min(255,v+36) for v in c)
        shade=lambda c: tuple(max(0,v-29) for v in c)
        d.line((6,3,26,3),INK,4)
        d.line((7,2,25,2),(169,136,89),2)
        d.polygon([(8,4),(24,4),(24,20),(21,23),(16,29),(9,22)],fill=dye,outline=INK,width=2)
        d.polygon([(19,6),(22,6),(22,19),(19,22)],fill=shade(dye))
        d.line((11,7,11,19),fill=lighten(dye),width=2)
        d.line((10,5,22,5),fill=lighten(dye))
        return out
    if name in ("red_x","target_x"):
        color=(201,61,42) if name=="red_x" else (219,201,155)
        for a,b in [((5,5),(26,26)),((26,5),(5,26))]:
            d.line((a,b),fill=INK,width=7)
        d.polygon([(4,3),(9,5),(26,23),(28,28),(23,25),(7,10)],fill=color)
        d.polygon([(28,3),(26,10),(8,26),(3,28),(6,22),(22,6)],fill=color)
        d.line((7,6,15,14),fill=tuple(min(v+47,255) for v in color),width=2)
        return out
    if name in ("player_off_limits","player_off_map"):
        bounds= (13,13,19,19) if name=="player_off_limits" else (9,9,23,23)
        d.ellipse(bounds,fill=(229,217,182),outline=INK,width=2)
        return out
    if name in ("player","blue_marker","red_marker","frame","target_point"):
        color={"player":(240,227,196),"blue_marker":(93,132,204),"red_marker":(205,67,53),
               "frame":(89,176,101),"target_point":(218,68,47)}[name]
        d.polygon([(17,2),(25,15),(25,22),(21,27),(16,28),(10,25),(8,21),(9,15)],
                  fill=color,outline=INK,width=3)
        d.line((11,18,16,8),fill=tuple(min(v+45,255) for v in color),width=2)
        if name=="target_point":
            return out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return out
    if name in ("ocean_monument","jungle_temple","trial_chambers"):
        stone={"ocean_monument":(85,151,145),"jungle_temple":(115,128,88),
               "trial_chambers":(157,117,78)}[name]
        d.polygon([(2,20),(6,20),(6,13),(11,13),(11,7),(21,7),(21,13),
                   (26,13),(26,20),(30,20),(30,27),(2,27)],fill=stone,outline=INK,width=2)
        d.line((8,15,24,15),fill=tuple(min(v+41,255) for v in stone),width=2)
        d.rectangle((13,20,19,27),fill=INK)
        if name=="ocean_monument":
            for x in (3,25):
                d.rectangle((x,10,x+3,16), fill=(161,197,163),outline=INK)
        if name=="trial_chambers":
            d.rectangle((12,9,20,15),fill=(62,103,97))
            d.line((16,10,16,14),fill=(188,172,116))
        return out
    if name=="desert_village":
        for x,y,w,h in [(3,11,8,15),(13,15,15,11),(21,10,7,15)]:
            d.rectangle((x,y,x+w,y+h),fill=(204,170,106),outline=INK,width=2)
            d.line((x+1,y,x+w-1,y),fill=(250,215,145),width=2)
        d.rectangle((14,19,18,25),fill=INK)
        return out
    village={"plains_village":((203,170,112),(135,105,62)),
             "taiga_village":((148,121,77),(88,95,62)),
             "snowy_village":((147,163,155),(224,226,203)),
             "savanna_village":((192,137,75),(157,89,58)),
             "swamp_hut":((143,122,77),(101,102,63)),
             "woodland_mansion":((136,108,85),(83,77,71))}
    wall,roof=village[name]
    wide=name=="woodland_mansion"
    left,right=(2,29) if wide else (5,26)
    d.rectangle((left+2,14,right-2,26),fill=wall,outline=INK,width=2)
    d.polygon([(left-1,15),(left+5,7),(right-7,6),(right+1,14),
               (right,17),(left,17)],fill=roof,outline=INK,width=2)
    d.line((left+5,8,right-8,7),fill=tuple(min(v+50,255) for v in roof),width=2)
    d.rectangle((13,19,16,25),fill=INK)
    if wide:
        for x in (7,20):
            d.rectangle((x,19,x+2,21),fill=(227,182,97))
        d.rectangle((22,3,25,9),fill=(95,88,78),outline=INK)
    if name=="swamp_hut":
        for x in (8,22):d.line((x,25,x,29),fill=INK,width=2)
    return out


def textured_face(texture, vertices, size):
    width,height=texture.size
    (x0,y0),(x1,y1),(x2,y2),(x3,y3)=vertices
    # The input mapping of a parallelogram is affine. Three corners determine its inverse.
    uv=np.linalg.solve([[x0,y0,1],[x1,y1,1],[x3,y3,1]],[[0,0],[width,0],[0,height]])
    patch=texture.transform(size,Image.Transform.AFFINE,tuple(uv.T.flatten()),Image.Resampling.BICUBIC)
    mask=Image.new("L",size)
    ImageDraw.Draw(mask).polygon(vertices,fill=255)
    out=Image.new("RGBA",size)
    out.paste(patch,(0,0),mask)
    return out


def workshop_emblem(block, out):
    def tile(suffix):
        with Image.open(out/(TEX+"block/"+block+"_"+suffix+".png")) as asset:
            return asset.convert("RGBA")
    result=Image.new("RGBA",(50,51))
    top=[(1,13),(23,2),(48,13),(26,25)]
    left=[(1,13),(26,25),(26,49),(1,36)]
    right=[(26,25),(48,13),(48,36),(26,49)]
    for suffix,quad in (("side",left),("front",right),("top",top)):
        result.alpha_composite(textured_face(tile(suffix),quad,result.size))
    return result


def toast(name,out):
    result=Image.new("RGBA",(80,80))
    def art(path):
        with Image.open(out/(TEX+path+".png")) as im:
            return im.convert("RGBA")
    if name=="wooden_planks":
        result.alpha_composite(art("block/oak_planks").resize((64,64)),(8,8))
    elif name=="recipe_book":
        result.alpha_composite(art("item/knowledge_book").resize((68,68),Image.Resampling.LANCZOS),(6,6))
    else:
        trunk=art("block/oak_log").resize((14,41),Image.Resampling.LANCZOS)
        result.alpha_composite(trunk,(32,38))
        # The oak leaf tile is biome tinted in the world. Use the local UI's fixed green.
        leaves=art("block/oak_leaves")
        pixels=np.array(leaves)
        pixels[:,:,:3]=np.clip(pixels[:,:,:3]*[.52,.74,.34],0,255)
        leaves=Image.fromarray(pixels).resize((60,54),Image.Resampling.LANCZOS)
        mask=Image.new("L",leaves.size)
        ImageDraw.Draw(mask).polygon([(2,27),(9,23),(7,15),(16,12),(22,2),(33,3),(42,1),
                                     (46,12),(55,17),(56,26),(59,32),(53,44),(43,45),
                                     (38,52),(28,48),(17,52),(5,46),(1,37)], fill=255)
        canopy=Image.new("RGBA",leaves.size)
        canopy.paste(leaves,(0,0),mask)
        result.alpha_composite(canopy,(9,2))
    return result


def recipe(source,name,out,base_panel):
    clean=source.copy()
    filler=Counter(clean.getdata()).most_common(1)[0][0]
    painter=ImageDraw.Draw(clean)
    book="filter" not in name
    if book:
        painter.rectangle((2,2,17,15),fill=filler)
    else:
        painter.rectangle((12,1,23,13),fill=filler)
    control=base_panel(clean)
    if book:
        with Image.open(out/(TEX+"item/knowledge_book.png")) as item:
            icon=item.convert("RGBA").resize((57,57),Image.Resampling.LANCZOS)
        control.alpha_composite(icon,(11,8))
    else:
        icon=workshop_emblem("furnace" if "furnace" in name else "crafting_table",out)
        control.alpha_composite(icon,(46,4))
    return control
