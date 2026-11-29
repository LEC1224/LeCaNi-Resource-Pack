"""Continuous glass sheets with visible exposed rims and occasional hand-cut glints."""
from copy import deepcopy

from PIL import Image, ImageDraw

from materials import DYES


PREFIX = "minecraft:block/lecani_glass/"
MODEL = "assets/minecraft/models/block/"
TEXTURE = "assets/minecraft/textures/block/"
PARTS = ("post", "side", "side_alt", "noside", "noside_alt")
PANES = ("glass",) + tuple(color+"_stained_glass" for color in DYES)


def reflection(index):
    im = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(im)
    # The two UV halves belong to opposite arms. A sparse glint never crosses a block joint.
    for x, y in (((12, 25), (42, 44)) if index == 1 else ((18, 45), (49, 20))):
        for step in range(7 if index == 1 else 5):
            xx, yy = x+step, y-step//2
            draw.point((xx, yy), fill=(159, 187, 191, 181))
            if 1 <= step <= 3:
                draw.point((xx, yy-1), fill=(202, 218, 216, 190))
        draw.line((x+3, y+3, x+5, y+2), fill=(160, 183, 185, 160))
    return im


def write_panes(out, van, source, write_json, save):
    directory = out / (MODEL+"lecani_glass")
    texdir = out / (TEXTURE+"lecani_glass")
    write_json(directory/"empty.json", {"textures": {"particle": "minecraft:block/glass"}, "elements": []})
    for index in (1, 2):
        save(reflection(index), texdir/("glint_"+str(index)+".png"))
    for part in PARTS:
        template = van.obj(MODEL+"template_glass_pane_"+part+".json")
        for element in template["elements"]:
            for side in ("up", "down"):
                if side in element["faces"]:
                    element["faces"][side]["cullface"] = side
        write_json(directory/("sheet_"+part+".json"), template)
        if part not in ("side", "side_alt"):
            continue
        for index in (1, 2):
            sheen = deepcopy(template)
            sheen["textures"] = {"particle": "#glint", "glint": PREFIX+"glint_"+str(index)}
            for el in sheen["elements"]:
                el["from"][0] -= .018
                el["to"][0] += .018
                el["faces"] = {direction: dict(face, texture="#glint")
                               for direction, face in el["faces"].items() if face["texture"] == "#pane"}
            write_json(directory/("glint_"+part+str(index)+".json"), sheen)
    for block in PANES:
        name = block+"_pane"
        with Image.open(source/(TEXTURE+block+".png")) as ref:
            fill = ref.convert("RGBA").getpixel((8, 8))
        if fill[3] == 0:
            fill = (0, 0, 0, 0)
        save(Image.new("RGBA", (64,64), fill), texdir/(block+"_body.png"))
        rim = Image.new("RGBA", (64,64))
        draw = ImageDraw.Draw(rim)
        color = (156,182,182) if fill[3] == 0 else tuple(round(.63*v+.37*c) for v,c in zip(fill,(161,177,180)))
        draw.rectangle((28,0,35,63), fill=color+(145,))
        draw.line((28,0,28,63), fill=tuple(min(255,v+21) for v in color)+(206,))
        draw.line((35,0,35,63), fill=tuple(max(0,v-22) for v in color)+(169,))
        save(rim, out/(TEXTURE+name+"_top.png"))
        state = van.obj("assets/minecraft/blockstates/"+name+".json")
        overlays = []
        for rule in state["multipart"]:
            original = rule["apply"]
            part = original["model"].split(name+"_")[-1]
            write_json(out/(MODEL+name+"_"+part+".json"), {"parent": PREFIX+"sheet_"+part,
                       "textures": {"pane": PREFIX+block+"_body", "edge": "minecraft:block/"+name+"_top"}})
            if part in ("side", "side_alt"):
                choices = [dict(original, model=PREFIX+"empty", weight=9)]
                choices += [dict(original, model=PREFIX+"glint_"+part+str(i), weight=weight)
                            for i, weight in ((1,2),(2,1))]
                overlays.append({"when": rule["when"], "apply": choices})
        state["multipart"].extend(overlays)
        write_json(out/("assets/minecraft/blockstates/"+name+".json"), state)
