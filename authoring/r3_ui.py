"""Construct the 1.21.11 GUI on its logical UV grid using four painted material studies."""
import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from materials import seed
from r3_ui_symbols import map_mark, recipe, toast
from server import BUTTONS, HUD, TEX
from sprites import animation_grid, epx


HERE = Path(__file__).resolve().parent
MATERIALS = ("stone", "leather", "brass", "linen")
GUI = TEX + "gui/"
FAMILY_ROOTS = (GUI, TEX + "mob_effect/", TEX + "map/")
INK = (38, 31, 27)
SCALE = 4
PANEL_VALUES = [0, 35, 55, 84, 111, 139, 165, 198, 223, 255]
PANEL_COLORS = [
    INK, (57, 49, 41), (83, 67, 49), (98, 82, 66), (112, 98, 82),
    (151, 137, 116), (181, 158, 119), (221, 208, 174), (233, 221, 191), (246, 236, 210)]
CONTROL_COLORS = [
    (32, 27, 24), (56, 46, 36), (68, 55, 42), (78, 65, 49), (88, 74, 57),
    (102, 86, 65), (143, 121, 85), (173, 149, 111), (204, 180, 133), (248, 234, 194)]
GLYPH_COLORS = [
    (31, 30, 29), (59, 53, 45), (77, 68, 56), (97, 88, 76), (118, 109, 96),
    (148, 137, 118), (175, 163, 143), (207, 194, 173), (226, 215, 191), (250, 242, 219)]


def lookup(colors):
    return np.stack([np.interp(np.arange(256), PANEL_VALUES, c) for c in zip(*colors)], -1)


PANEL, CONTROL, GLYPH = map(lookup, (PANEL_COLORS, CONTROL_COLORS, GLYPH_COLORS))


@lru_cache(None)
def samples():
    atlas = Image.open(HERE / "masters/r3_ui/surfaces.png").convert("L")
    w, h = atlas.size
    result = {}
    for i, name in enumerate(MATERIALS):
        x, y = i % 2 * w // 2, i // 2 * h // 2
        # Keep only the center of each study. Reflect its boundary so broad panels tile smoothly.
        a = np.asarray(atlas.crop((x+6, y+6, x+w//2-6, y+h//2-6)).resize(
            (128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
        a = np.clip((a - a.mean()) / max(float(a.std()), 1), -2.5, 2.5)
        result[name] = np.block([[a, a[:, ::-1]], [a[::-1], a[::-1, ::-1]]])
    return result


def study(name, height, width, phase=0):
    a = samples()[name]
    y = np.arange(height) + phase % 251
    x = np.arange(width) + (phase // 251) % 251
    first = a[np.ix_(y % a.shape[0], x % a.shape[1])]
    # Break the symmetry of reflected shell and leather motifs on a full-width panel.
    if name in ("stone","leather") and width > 80:
        second = a[np.ix_((y*3//4+53) % a.shape[0],(x*5//7+37) % a.shape[1])]
        return first*.56+second*.44
    return first


def image(rgb, alpha):
    a = np.empty((*alpha.shape, 4), dtype=np.uint8)
    a[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    a[:, :, 3] = alpha
    a[alpha == 0] = 0
    return Image.fromarray(a)


def native_shape(source, squares):
    a = np.array(source.convert("RGBA"))
    a[a[:, :, 3] == 0] = 0
    if squares:
        return np.repeat(np.repeat(a, SCALE, axis=0), SCALE, axis=1)
    return epx(epx(a))


def pigment(a, ramp):
    rgb = a[:, :, :3].astype(np.float32)
    luma = np.rint(rgb @ np.array([.26, .63, .11], np.float32)).astype(np.uint8)
    chroma = np.ptp(rgb, axis=2)
    # An enamel's local hue identifies status, dye and warning families. Only neutral
    # structure becomes stone, bronze, hide or ink; colored regions keep their own palette.
    color_weight = np.minimum(chroma / 39, 1)[:, :, None]
    enamel = rgb * (.92, .90, .85) + (9, 8, 9)
    return ramp[luma] * (1 - color_weight) + enamel * color_weight, luma


def grain(rgb, detail):
    return rgb + detail[:, :, None] * np.array([1.0, .94, .81])


def foreground(a, kind, key):
    rgb, luma = pigment(a, GLYPH)
    h, w = luma.shape
    occupied = (a[:, :, 3] > 0).astype(np.uint8)
    pad = np.pad(occupied, 1)
    depth = cv2.distanceTransform(pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
    # Directional cuts light the upper and left rim, with a dark return below it.
    relief = np.clip((depth-np.roll(depth, 1, 0))*.72 +
                     (depth-np.roll(depth, 1, 1))*.45, -1, 1) * np.maximum(0, 1-depth/7)*18
    detail = study("brass" if kind == "metal" else "linen", h, w, seed(key)) * 2.7
    return image(grain(rgb, relief + detail), a[:, :, 3])


def panel(a, key, is_control=False):
    rgb, luma = pigment(a, CONTROL if is_control else PANEL)
    h, w = luma.shape
    if is_control:
        detail = np.where(luma > 150, study("brass", h, w)*5, study("leather", h, w)*4)
    else:
        detail = np.where(luma >= 160, study("stone", h, w)*4, study("leather", h, w)*3.2)
        detail = np.where((luma >= 54) & (luma <= 58), study("brass", h, w)*4.5, detail)
    # Fine cast lips outline holes in the exact UV positions of the game template.
    # No halo can extend from the panel into another UV island.
    grad = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)*.07
    grad += cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)*.09
    rgb = grain(rgb, detail + np.clip(grad, -11, 11))
    return image(rgb, a[:, :, 3])


@lru_cache(None)
def slot():
    """One recessed 18-unit item pocket, including the four native bevel strips."""
    w = 72
    x, y = np.meshgrid(np.arange(w), np.arange(w))
    leather = study("leather", w, w)
    brass = study("brass", w, w)
    color = np.broadcast_to([149., 133., 112.], (w, w, 3)).copy()
    depth = np.minimum.reduce((x, y, w-1-x, w-1-y))
    color += (np.minimum(depth-8, 0)*1.45 + leather*3)[:, :, None] * [1, .94, .83]
    for thickness, upper, lower in [
            (4, (68, 55, 43), (231, 213, 176)), (3, (94, 76, 56), (211, 190, 147)),
            (2, (108, 90, 65), (191, 168, 124)), (1, (99, 83, 62), (199, 175, 135))]:
        edge = depth == thickness-1
        light = np.minimum(x, y) < np.minimum(w-1-x, w-1-y)
        color[edge] = np.where(light[:, :, None], upper, lower)[edge] + brass[edge, None]*3
    return image(color, np.full((w, w), 255, np.uint8))


def slot_locations(source):
    """Match just the four bevel strips; icons and filled centers never affect detection."""
    a = np.asarray(source.convert("RGBA"))
    h, w = a.shape[:2]
    if h < 18 or w < 18:
        return []
    good = np.ones((h-17, w-17), bool)
    for x, y, value in [(1, 0, 55), (8, 0, 55), (16, 0, 55), (0, 3, 55), (0, 15, 55),
                         (17, 1, 255), (17, 12, 255), (3, 17, 255), (14, 17, 255)]:
        pixel = a[y:y+h-17, x:x+w-17]
        good &= (pixel[:, :, 3] == 255) & np.all(pixel[:, :, :3] == value, axis=2)
    return list(zip(*np.nonzero(good)))


def inventory_panel(source, key):
    out = panel(native_shape(source, True), key)
    for y, x in slot_locations(source):
        # Preserve the occasional stamped equipment hint in the well.
        patch = np.asarray(source.crop((x, y, x+18, y+18)).convert("RGBA"))
        allowed = np.ones((18, 18), bool)
        allowed[1:17, 1:17] = np.all(patch[1:17, 1:17] == (139, 139, 139, 255), axis=2)
        mask = Image.fromarray(allowed.astype(np.uint8)*255).resize((72,72), Image.Resampling.NEAREST)
        out.paste(slot(), (x*4, y*4), mask)
    # Small cast pins occupy the otherwise empty corner of the interface casing.
    # Respect irregular UV islands and buttons at the corners of creative tabs.
    occupied = source.getchannel("A").getbbox()
    draw = ImageDraw.Draw(out)
    if occupied:
        l, t, r, b = occupied
        for x in (l+4, r-5):
            for y in (t+4, b-5):
                if source.getpixel((x,y)) != (198,198,198,255):
                    continue
                u, v = x*4, y*4
                draw.ellipse((u-3,v-2,u+3,v+4), fill=(127,106,75))
                draw.ellipse((u-2,v-3,u+3,v+2), fill=(197,171,122))
                draw.line([(u-1,v+1),(u+1,v-1)], fill=(100,81,59))
                draw.point((u-1,v-2), fill=(252,227,165))
    return out


HEART_FILLS = {
    "normal": (191, 49, 42), "poisoned": (136, 137, 42), "frozen": (94, 184, 231),
    "absorbing": (226, 172, 54), "withered": (76, 70, 74), "vehicle": (175, 107, 65)}
VESSEL = [(1,9),(7,3),(13,2),(17,6),(19,6),(23,2),(29,3),(34,8),(35,15),
          (32,20),(24,28),(18,34),(15,33),(6,24),(1,18),(0,14)]
JEWEL = [(4,10),(8,6),(12,5),(16,8),(18,11),(21,8),(25,5),(28,6),(32,10),(32,15),
         (29,20),(18,31),(14,28),(6,20),(3,15)]


def heart(name):
    im = Image.new("RGBA", (36, 36))
    d = ImageDraw.Draw(im)
    blinking = "blinking" in name
    if "container" in name:
        d.polygon(VESSEL, fill=(51,44,41), outline=(250,233,193) if blinking else (37,27,26))
        d.line(VESSEL[:9], fill=(244,211,151) if blinking else (151,124,90), width=2)
        d.polygon(JEWEL, fill=(72,61,52), outline=(43,34,31))
        if "hardcore" in name or "vehicle" in name:
            d.line([(3,14),(6,20),(14,28)], (180,149,101), 2)
        return im
    family = next((v for v in HEART_FILLS if v in name), "normal")
    base = np.array(HEART_FILLS[family])
    if blinking:
        base = base*.56 + np.array([255, 244, 217])*.44
    shade = lambda value: tuple(np.clip(base+value, 0, 255).astype(int))
    d.polygon(JEWEL, fill=shade(0), outline=shade(-39))
    d.polygon([(4,10),(8,6),(12,6),(15,9),(11,9),(7,14),(5,15)], fill=shade(28))
    d.polygon([(18,11),(24,6),(28,7),(30,10),(26,9),(21,15)], fill=shade(15))
    d.polygon([(6,18),(15,23),(19,24),(29,16),(26,22),(18,30),(12,24)], fill=shade(-22))
    d.line([(7,11),(9,8),(11,8)], fill=shade(102), width=2)
    if "hardcore" in name:
        for x in (8, 21):
            d.polygon([(x,13),(x+6,16),(x+6,18),(x+3,17)], fill=shade(-81))
        d.line([(15,21),(18,18),(20,21)], fill=shade(-67))
    elif family == "frozen":
        d.line([(25,9),(20,17),(24,16),(19,24)], fill=shade(61), width=2)
    elif family == "poisoned":
        d.ellipse((22,12,24,15), fill=shade(-43))
        d.point((20,20), fill=shade(-47))
    elif family == "withered":
        d.line([(25,10),(21,14),(24,14),(19,20)], fill=shade(38))
    elif family == "vehicle":
        d.line([(7,19),(13,21),(19,23),(26,19)], fill=(199,175,132), width=2)
    if "half" in name:
        im.paste((0,0,0,0), (20,0,36,36))
    return im


def armor(name):
    im = Image.new("RGBA", (36, 36))
    d = ImageDraw.Draw(im)
    plate = [(1,9),(6,3),(11,3),(13,9),(17,13),(22,8),(24,3),(29,3),
             (34,9),(35,16),(29,19),(28,31),(25,34),(10,34),(7,31),(6,19),(0,16)]
    d.polygon(plate, fill=(70,63,57), outline=INK)
    d.line(plate[:12], (158,138,102), 2)
    if name.endswith("empty"):
        d.line([(9,20),(12,22),(24,22),(26,19)], (93,82,68), 2)
        return im
    base = im.copy()
    d.polygon([(2,10),(7,5),(11,5),(12,11),(17,15),(22,11),(25,5),(29,5),
               (32,10),(32,14),(27,16),(25,30),(22,32),(12,31),(9,28),(8,17),(2,15)],
              fill=(154,160,153), outline=(83,87,84))
    d.polygon([(10,15),(16,18),(16,28),(12,28)], fill=(198,199,178))
    d.polygon([(18,18),(25,14),(24,26),(18,30)], fill=(119,132,132))
    d.line([(4,11),(8,7),(10,7)], (224,218,181), 2)
    d.line([(10,28),(15,30),(20,30),(24,28)], (198,173,117), 2)
    if "half" in name:
        im.paste(base.crop((19,0,36,36)), (19,0))
    return im


def food(name):
    im = Image.new("RGBA", (36,36))
    d = ImageDraw.Draw(im)
    # Dried meat and a split bone form a single leg. Use the same outline for the
    # empty container and both fill fractions so the HUD can layer them.
    leg = [(2,12),(4,7),(9,4),(16,4),(21,7),(23,13),(22,18),(25,25),
           (29,27),(32,26),(34,28),(33,31),(31,31),(31,34),(28,34),(26,31),
           (21,29),(17,24),(12,23),(7,21),(3,18)]
    sick = "hunger" in name
    d.polygon(leg, fill=(68,73,48) if sick else (80,67,51), outline=INK)
    d.line(leg[:7], (123,142,77) if sick else (141,122,84), 2)
    empty = im.copy()
    if "empty" in name:
        return im
    meat = [(128,80,45),(172,109,59),(205,152,86),(103,53,37)]
    if "hunger" in name:
        meat = [(102,98,48),(132,132,70),(175,159,89),(78,78,45)]
    d.polygon([(3,12),(6,8),(10,6),(15,6),(20,9),(21,14),(20,19),
               (23,24),(20,27),(16,22),(10,21),(5,18)], fill=meat[0], outline=meat[3])
    d.polygon([(5,12),(9,8),(14,7),(19,10),(18,15),(14,18),(8,17)], fill=meat[1])
    d.line([(7,13),(10,10),(13,9)], fill=meat[2], width=2)
    d.line([(15,19),(19,16)], fill=meat[3], width=2)
    d.line([(22,25),(29,30),(32,28)], fill=(231,210,161), width=3)
    d.line([(28,30),(29,32)], fill=(188,163,118), width=2)
    if "half" in name:
        im.paste(empty.crop((18,0,36,36)), (18,0))
    return im


def legacy_widget(source, name, size):
    box = HUD.get(name) or BUTTONS[name]
    art = source.crop(box).resize(size, Image.Resampling.NEAREST)
    a = native_shape(art, True)
    out = panel(a, name, is_control=True)
    w, h = out.size
    draw = ImageDraw.Draw(out)
    if name in BUTTONS:
        focused = name == "button_highlighted"
        disabled = name == "button_disabled"
        if disabled:
            dull = np.array(out)
            gray = dull[:, :, :3].mean(axis=2, keepdims=True)
            dull[:, :, :3] = gray * [.87,.84,.80]
            return Image.fromarray(dull)
        edge = (247,228,180) if focused else (161,135,94)
        if focused:
            draw.rectangle((1,1,w-2,h-2), outline=(246,231,187), width=3)
        # Hand-filed corner tabs fit wholly inside the three-unit nine-slice border.
        for left in (True, False):
            for top in (True, False):
                cx = 5 if left else w-6
                cy = 5 if top else h-6
                sx, sy = 1 if left else -1, 1 if top else -1
                draw.line([(cx+sx*6,cy), (cx+sx,cy), (cx,cy+sy), (cx,cy+sy*6)], edge, 2)
    if name == "hotbar_selection":
        # Retain the open center and original server silhouette, brighten its opaque rim.
        rgba = np.array(out)
        solid = rgba[:, :, 3] >= 238
        levels = np.asarray(art.convert("L").resize(out.size, Image.Resampling.NEAREST))
        rgba[solid, :3] = np.stack((np.minimum(255,120+levels*.53),
                                    np.minimum(254,90+levels*.53), 53+levels*.46), 2)[solid]
        out = Image.fromarray(rgba)
    return out


def surface(source, key, material):
    a = native_shape(source, True)
    h, w = a.shape[:2]
    rgb = a[:, :, :3].astype(float)
    if material == "linen" and key.endswith("_background.png") and not key.startswith("map/"):
        rgb = rgb*.84 + (12, 9, 6)
    d = study(material, h, w, seed(key))
    return image(grain(rgb, d*(3.0 if material == "linen" else 5.0)), a[:, :, 3])


def sign(source, wood):
    canvas = Image.new("RGBA", (64,64))
    data = np.asarray(wood.resize((64,64), Image.Resampling.LANCZOS).convert("RGB"), dtype=float)
    sample = np.asarray(source.convert("RGB"))[6:,1:15].reshape(-1,3).mean(0)
    # The writing field follows the actual species' board cut in a calm middle tone.
    timber = (data-data.mean((0,1))) * .5 + sample
    canvas.paste(image(timber[:8], np.full((8,64),255,np.uint8)), (0,0))
    canvas.paste(image(timber[8:48,4:60], np.full((40,56),255,np.uint8)), (4,24))
    d = ImageDraw.Draw(canvas)
    edge = lambda delta: tuple(np.clip(sample+delta,0,255).astype(int))
    d.line((4,24,59,24), fill=edge(18), width=2)
    d.line((4,63,59,63), fill=edge(-35), width=2)
    d.line((0,7,63,7), fill=edge(-28))
    for x in (11,51):
        for y in (0,7,14,21):
            d.rounded_rectangle((x-3,y,x+3,y+8), radius=2, fill=(55,52,46), outline=(48,43,38))
            d.line([(x-1,y+2),(x,y+1),(x+1,y+1)], fill=(190,177,144))
            if y in (7,14):
                d.line((x,y+3,x,y+5), fill=(0,0,0,0))
        d.ellipse((x-3,24,x+3,28), fill=(102,91,68), outline=(73,64,49))
        d.point((x-1,25), fill=(205,186,145))
    return canvas


def tooltip(source, name):
    a = native_shape(source, True)
    h, w = a.shape[:2]
    if name == "background":
        rgb = np.array([31, 29, 29]) + study("leather", h, w)[:, :, None]*1.0
    else:
        y, x = np.indices((h, w))
        t = (x+y)/(w+h)
        rgb = np.array([253,213,143]) - t[:, :, None]*[67,70,58]
    return image(rgb, a[:, :, 3])


def classify(rel):
    name = Path(rel).stem
    if rel.startswith("gui/title/"):
        return "Wordmark" if name in ("realms","minceraft") else "Inherited title or panorama"
    if rel == "gui/realms/empty_frame.png":
        return "Inlaid control"
    if rel.startswith("gui/presets/") or rel.startswith("gui/realms/"):
        return "Original world preview"
    if rel in ("gui/sprites/hud/"+k+".png" for k in HUD) or rel in (
            "gui/sprites/widget/"+k+".png" for k in BUTTONS):
        return "Server widget"
    if rel.startswith("gui/sprites/hud/heart/"):
        return "Jewel heart"
    if rel.startswith("gui/sprites/hud/armor_"):
        return "Armor gauge"
    if rel.startswith("gui/sprites/hud/food_"):
        return "Hunger gauge"
    if rel.startswith(("gui/sprites/hud/crosshair", "gui/sprites/hud/locator_bar_dot/",
                       "gui/sprites/hud/locator_bar_arrow_")) or (
            "slot_highlight" in rel or "notched_" in rel):
        return "Game-composited mask"
    if rel.startswith("gui/sprites/tooltip/"):
        return "Tooltip"
    if rel.startswith("gui/sprites/recipe_book/") and ("filter" in name or name in ("button","button_highlighted")):
        return "Recipe emblem"
    if rel.startswith("gui/sprites/toast/") and name in ("wooden_planks","tree","recipe_book"):
        return "Tutorial illustration"
    if rel.startswith("gui/sprites/container/") and (name == "error" or name=="out_of_stock" or
            name in ("burn_progress","lit_progress","brew_progress","bubbles","fuel_length","trade_arrow",
                     "trade_arrow_out_of_stock")):
        return "Workstation overlay"
    if rel == "gui/sprites/container/slot.png":
        return "Item pocket"
    if rel.startswith("gui/container/") or rel in (
            "gui/recipe_book.png","gui/advancements/window.png","gui/demo_background.png"):
        return "Inventory layout"
    if rel.startswith("map/decorations/"):
        return "Map symbol"
    if rel.startswith("mob_effect/"):
        return "Effect icon"
    if rel.startswith("map/") or rel == "gui/book.png":
        return "Parchment"
    if rel.startswith("gui/hanging_signs/"):
        return "Species sign"
    if rel.startswith("gui/advancements/backgrounds/"):
        return "Advancement backdrop"
    if not rel.startswith("gui/sprites/"):
        return "Menu surface"
    if rel.startswith("gui/sprites/container/slot/"):
        return "Equipment stamp"
    if rel.startswith(("gui/sprites/widget/", "gui/sprites/dialog/")):
        return "Menu control"
    if rel.startswith(("gui/sprites/boss_bar/", "gui/sprites/hud/")) and (
            "bar_" in name or "progress" in name or "background" in name and "boss_bar/" in rel):
        return "Meter"
    if rel.startswith(("gui/sprites/toast/", "gui/sprites/advancements/", "gui/sprites/recipe_book/",
                       "gui/sprites/container/","gui/sprites/social_interactions/","gui/sprites/popup/")) and (
            any(k in name for k in ("tab","slot","scroller","frame","background","pattern","recipe",
                                    "button","overlay","box","text_field","trade_arrow","filter")) or
            name in ("tutorial","system","now_playing","advancement")):
        return "Inlaid control"
    return "HUD or menu pictogram"


ADVANCEMENT_BLOCKS = {"stone":"stone","adventure":"sandstone_top","end":"end_stone",
                      "nether":"netherrack","husbandry":"dirt"}


def render(source, rel, family, server, out):
    name = Path(rel).stem
    if family == "Inherited title or panorama":
        return None
    if family in ("Wordmark", "Original world preview", "Game-composited mask"):
        return source.resize((source.width*4, source.height*4), Image.Resampling.NEAREST)
    if family == "Server widget":
        return legacy_widget(server, name, source.size)
    if family == "Map symbol":
        return map_mark(source,name)
    if family == "Recipe emblem":
        return recipe(source,name,out,lambda clean:panel(native_shape(clean,True),rel))
    if family == "Tutorial illustration":
        return toast(name,out)
    if family == "Workstation overlay":
        # Original baked opaque GUI grey. The backdrop now belongs to the continuous
        # limestone panel. Cut away the matte behind each separately composited indicator.
        sprite = np.array(source)
        sprite[np.all(sprite == (198,198,198,255),axis=2)]=0
        return foreground(native_shape(Image.fromarray(sprite),False),"metal",rel)
    if family == "Jewel heart":
        return heart(name)
    if family == "Armor gauge":
        return armor(name)
    if family == "Hunger gauge":
        return food(name)
    if family == "Item pocket":
        return slot()
    if family == "Inventory layout":
        return inventory_panel(source, name)
    if family == "Tooltip":
        return tooltip(source, name)
    if family == "Advancement backdrop":
        return Image.open(out/(TEX+"block/"+ADVANCEMENT_BLOCKS[name]+".png")).convert("RGBA")
    if family == "Species sign":
        with Image.open(out/(TEX+"block/"+name+"_planks.png")) as wood:
            return sign(source, wood)
    if family in ("Menu surface","Parchment"):
        return surface(source, rel, "linen")
    rect = family in ("Meter","Menu control","Inlaid control")
    shape = native_shape(source, rect)
    if rect:
        return panel(shape, rel, family == "Menu control")
    return foreground(shape, "linen" if family in ("Map symbol","Effect icon") else "metal", rel)


def write_ui(out, van, source):
    """Write UI resources and logical-scale slice contracts. Return all audit methods by path."""
    out = Path(out)
    server = Image.open(Path(source)/(GUI+"widgets.png")).convert("RGBA")
    rows, methods = [], {}
    for path in sorted(n for n in van.names if n.endswith(".png") and n.startswith(FAMILY_ROOTS)):
        rel = path[len(TEX):]
        family = classify(rel)
        ref = van.image(path)
        meta = van.obj(path+".mcmeta") if path+".mcmeta" in van.names else {}
        if "animation" in meta:
            art=Image.new("RGBA",(ref.width*SCALE,ref.height*SCALE))
            for rect in animation_grid(ref,meta):
                frame=render(ref.crop(rect), rel, family, server, out)
                art.paste(frame,(rect[0]*SCALE,rect[1]*SCALE))
        else:
            art = render(ref, rel, family, server, out)
        if art is not None:
            assert art.size == (ref.width*4, ref.height*4), path
            dest = out/path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if art.getchannel("A").getextrema() == (255,255):
                art = art.convert("RGB")
            art.save(dest, compress_level=6)
            if meta:
                for dim in ("width","height"):
                    if dim in meta.get("animation", {}):
                        meta["animation"][dim] *= SCALE
                (out/(path+".mcmeta")).write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n",
                                                 encoding="utf8")
        scaling = meta.get("gui", {}).get("scaling", {})
        contract = scaling.get("type","single")
        if contract != "single":
            contract += " " + json.dumps(scaling, separators=(",",":"), sort_keys=True)
        rows.append((path, family, "inherited" if art is None else "included",
                     "%sx%s"%ref.size, "%sx%s"%art.size if art else "", contract))
        methods[path] = family
    audit_dir = out/"authoring"
    audit_dir.mkdir(exist_ok=True, parents=True)
    with (audit_dir/"r3-ui-audit.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("resource","art_treatment","resolution_policy","logical_size","native_size","uv_contract"))
        writer.writerows(rows)
    return methods
