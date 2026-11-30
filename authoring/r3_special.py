"""Paint the UV sheets that vanilla's special block and item renderers consume."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ENTITY = "assets/minecraft/textures/entity/"
MATERIALS = ("oak", "pewter", "copper", "linen", "clay", "leather")
GOLD = (176, 132, 68)


def color(tone, offset=0):
    return tuple(np.clip(np.asarray(tone) + offset, 0, 255).astype("uint8"))


@lru_cache(None)
def relief(kind):
    sheet = Image.open(HERE / "masters/r3_furnishings/materials.png").convert("L")
    i = MATERIALS.index(kind)
    step = sheet.width // 3
    u, v = i % 3 * step, i // 3 * step
    cell = np.asarray(sheet.crop((u, v, u + step, v + step)), dtype=float)
    return np.clip((cell - np.median(cell)) / max(5, cell.std()), -2.7, 2.7)


def swatch(kind, size, tone, strength=7, phase=(0, 0)):
    grain = relief(kind)
    x = (np.arange(size[0]) + phase[0]) % grain.shape[1]
    y = (np.arange(size[1]) + phase[1]) % grain.shape[0]
    channels = np.asarray(tone) + grain[np.ix_(y, x)][:, :, None] * strength
    return Image.fromarray(np.uint8(np.clip(channels, 0, 255)), "RGB")


def alpha_islands(image, ref):
    image = image.convert("RGBA")
    image.putalpha(ref.getchannel("A").resize(image.size, Image.Resampling.NEAREST))
    return image


def tack(draw, x, y, tone):
    draw.line((x - 1, y, x + 1, y), fill=color(tone, -25))
    draw.line((x, y - 1, x, y + 1), fill=color(tone, -25))
    draw.point((x, y - 1), fill=color(tone, 36))


def case_face(size, tone, medium, part, paired, phase, trapped):
    w, h = size
    face = swatch(medium, size, tone, 8, (phase, part * 3))
    draw = ImageDraw.Draw(face)
    broad = h >= 35
    if medium == "oak":
        # Single and double chests follow the same board heights around their perimeter.
        for y in (range(16, h - 3, 18) if broad else ()):
            draw.line((0, y, w - 1, y), fill=color(tone, -24))
            draw.line((0, y + 1, w - 1, y + 1), fill=color(tone, 12))
        if not paired:
            for u in (2, w - 5):
                draw.rectangle((u, 0, u + 2, h - 1), fill=color(tone, -17))
                if broad:
                    tack(draw, u + 1, 6, tone)
                    tack(draw, u + 1, h - 6, tone)
    else:
        draw.line((0, 1, w, 1), fill=color(tone, 20))
        for u in range(7, w - 3, 17):
            tack(draw, u, 4, tone)
        if not paired and broad:
            draw.line((3, 5, 3, h - 4), fill=color(tone, -17))
            draw.line((4, 5, 4, h - 4), fill=color(tone, 12))
    for y, delta in ((0, -30), (2, 15), (h - 2, -14), (h - 1, -32)):
        draw.line((0, y, w - 1, y), fill=color(tone, delta))
    if trapped and h == 20:
        draw.line((0, h - 4, w - 1, h - 4), fill=(126, 59, 42))
    if paired:
        # Both possible meeting edges carry identical texels on every mating row.
        # Keep the board joints and carry grain through the join without a false post.
        a = np.asarray(face).copy()
        edge = np.round((a[:, 1].astype(float) + a[:, -2]) / 2)
        for i in range(3):
            f = i / 3
            for j in (i, w - 1 - i):
                a[:, j] = np.uint8(a[:, j] * f + edge * (1 - f))
        face = Image.fromarray(a)
    return face


def chest(ref, name):
    paired = name.endswith(("_right", "_left"))
    w = 15 if paired else 14
    sheet = Image.new("RGB", (256, 256))
    kind = "copper" if "copper" in name else "oak"
    tones = {"oxidized": (76, 150, 130), "weathered": (102, 143, 113),
             "exposed": (156, 117, 84), "copper": (176, 106, 74),
             "trapped": (161, 111, 62), "normal": (155, 109, 62)}
    tone = next(v for key, v in tones.items() if key in name)
    def place(u, v, width, height, part, light=0, interior=False):
        size = (4 * width, 4 * height)
        t = color(tone, light)
        if interior:
            face = swatch("oak", size, (38, 27, 19), 3)
        else:
            face = case_face(size, t, kind, part, paired, part * 11, "trapped" in name)
        sheet.paste(face, (u * 4, v * 4))
    for i, x in enumerate((14, 14 + w)):
        place(x, 0, w, 14, i, -6 if i == 0 else 3)
        place(x, 19, w, 14, i + 2, interior=i == 1)
    for i, (x, width) in enumerate(((0, 14), (14, w), (14 + w, 14), (28 + w, w))):
        place(x, 14, width, 5, 4 + i)
        place(x, 33, width, 10, 8 + i)
    # Latches are independent moving cubes. Their half-forms have separate UV islands.
    latch = swatch("pewter", (24, 20), (138, 136, 123), 10)
    d = ImageDraw.Draw(latch)
    for x in (1, 5, 13, 17):
        d.line((x, 1, x, 19), fill=(188, 182, 154))
    d.line((0, 16, 23, 16), fill=(82, 79, 68))
    sheet.paste(latch, (0, 0))
    return alpha_islands(sheet, ref)


def bed(ref):
    # Dyed wool, white linen and timber occupy fixed faces on both bed halves.
    width, height = ref.size
    scale = 4
    orig = np.asarray(ref)
    dye = np.median(orig[32:41, 8:20, :3], axis=(0, 1)) * .84 + (16, 11, 8)
    size = (width * scale, height * scale)
    sheet = swatch("oak", size, (140, 104, 66), 7)
    pillow = swatch("linen", (96, 32), (221, 215, 192), 6)
    pd = ImageDraw.Draw(pillow)
    pd.line((1, 4, 94, 4), fill=(172, 161, 139))
    for x in range(4, 94, 5):
        pd.line((x, 5, x + 2, 5), fill=(238, 233, 213))
    sheet.paste(pillow, (8, 24))
    sheet.paste(pillow.crop((16, 0, 80, 16)), (24, 8))
    duvet = swatch("linen", (96, 96), dye, 6)
    d = ImageDraw.Draw(duvet)
    for y in (1, 4, 9, 79, 84, 90):
        d.line((0, y, 95, y), fill=color(dye, 18 if y % 2 else -17))
    for x in range(-8, 104, 7):
        for y in (6, 81):
            d.line((x, y, x + 2, y + 1, x + 4, y), fill=color(dye, 32))
    sheet.paste(duvet.crop((0, 0, 96, 32)), (8, 56))
    sheet.paste(duvet.crop((0, 32, 96, 96)), (8, 112))
    sheet.paste(duvet.crop((16, 80, 80, 96)), (88, 96))
    return alpha_islands(sheet, ref)


def sign(ref, hanging):
    source = np.asarray(ref)
    # Sample the writing field in the exact species hue. Keep contrast gentle behind glyphs.
    sample = source[15:22, 4:14] if hanging else source[4:12, 5:23]
    tone = np.median(sample[:, :, :3], axis=(0, 1))
    size = tuple(v * 4 for v in ref.size)
    sheet = swatch("oak", size, tone, 5)
    d = ImageDraw.Draw(sheet)
    top, bottom = (56, 95) if hanging else (8, 55)
    for y, delta in ((top + 1, 12), (bottom - 2, -12), (bottom, -18)):
        d.line((0, y, size[0] - 1, y), fill=color(tone, delta))
    if hanging:
        # Timber rails and metal bands share the six top UV rows. Chains have their own masks.
        bands = np.zeros(source.shape[:2], bool)
        rail = source[:6, :, :3].astype(float)
        bands[:6] = np.max(rail, axis=2) - np.min(rail, axis=2) < 22
        bands[6:12] = True
        mask = Image.fromarray(bands.astype("uint8") * 255).resize(size, Image.Resampling.NEAREST)
        sheet.paste(swatch("pewter", size, (93, 96, 97), 13), mask=mask)
    else:
        post = swatch("oak", (64, 32), color(tone, -14), 8).transpose(Image.Transpose.ROTATE_90)
        sheet.paste(post, (0, 56))
    return alpha_islands(sheet, ref)


def decorated(ref, key, plain_ref):
    size = tuple(v * 4 for v in ref.size)
    sheet = swatch("clay", size, (148, 82, 61), 6)
    d = ImageDraw.Draw(sheet)
    if key != "decorated_pot_base":
        for y, delta in ((3, 9), (5, -8), (58, -10), (59, 8)):
            d.line((4, y, size[0] - 5, y), fill=color((148, 82, 61), delta))
    if key.endswith("_pottery_pattern"):
        # Sherds carry painted dark and light mineral slips, with different marks on each face.
        src = np.asarray(ref)[:, :, :3].astype(float)
        toned = src @ np.array([.30, .59, .11])
        plain = np.asarray(plain_ref)[:, :, :3].astype(float) @ np.array([.30, .59, .11])
        delta = Image.fromarray(np.uint8(np.clip(128 + (toned - plain) * 1.38, 0, 255)))
        incised = np.asarray(delta.resize(size, Image.Resampling.BICUBIC)).astype(float) - 128
        result = np.asarray(sheet).astype(float) + incised[:, :, None] * np.array([1.05, .95, .79])
        sheet = Image.fromarray(np.uint8(np.clip(result, 0, 255)))
    if key == "decorated_pot_base":
        for y in (32, 38, 41):
            d.line((0, y, size[0], y), fill=color((148, 82, 61), 10 if y == 38 else -11))
    return alpha_islands(sheet, ref)


def book(ref):
    # Unused UV background in the original book is opaque black.
    sheet = Image.new("RGB", (256, 128))
    for x in (0, 44):
        cover = swatch("leather", (44, 40), (99, 52, 38), 9)
        d = ImageDraw.Draw(cover)
        d.rectangle((3, 3, 40, 36), outline=GOLD)
        for u in (7, 36):
            for v in (7, 32):
                tack(d, u, v, GOLD)
        d.line((16, 19, 21, 13, 27, 19, 21, 25, 16, 19), fill=GOLD, width=2)
        sheet.paste(cover, (x, 0))
    sheet.paste(swatch("leather", (24, 40), (101, 58, 34), 6), (88, 0))
    for i, (x, w) in enumerate(((0, 48), (48, 48), (96, 40))):
        leaf = swatch("linen", (w, 36), (211, 197, 158), 3)
        d = ImageDraw.Draw(leaf)
        d.line((2, 1, 2, 34), fill=(171, 145, 105))
        for j in range(5):
            y = 7 + 5 * j
            for u in range(6, w - 6, 10):
                line = 3 + (j * 3 + u + i) % 5
                d.line((u, y, u + line, y), fill=(139, 112, 80))
                d.point((u + 1, y - 1), fill=(127, 103, 75))
        sheet.paste(leaf, (x, 40))
    return alpha_islands(sheet, ref)


def material_zones(ref, medium, amplitude):
    # Used on sculpted UVs whose casting, heraldry, or seasonal art determines the silhouette.
    size = tuple(v * 4 for v in ref.size)
    pre = ref.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    base = np.asarray(pre).astype(float)
    proto = np.asarray(swatch(medium, size, (128, 128, 128), amplitude)).astype(float) - 128
    val = base.mean(axis=2)[:, :, None]
    rgb = np.clip(base + proto * np.minimum(val / 55, 1), 0, 255).astype("uint8")
    return alpha_islands(Image.fromarray(rgb), ref)


def special_image(key, ref, plain_ref):
    family, _, name = key.partition("/")
    if family == "chest":
        if name.startswith(("christmas", "ender")):
            return material_zones(ref, "linen" if "christmas" in name else "pewter", 9), "seasonal wrapping or ender mineral inlay"
        return chest(ref, name), "fitted wood or copper case and moving metal latch"
    if family == "bed":
        return bed(ref), "dyed woven coverlet, stitched pillow and bedstead"
    if family == "signs":
        return sign(ref, name.startswith("hanging/")), "quiet writing field and separate attachment hardware"
    if family == "decorated_pot":
        return decorated(ref, name, plain_ref), "wheel-thrown clay and registered slip motif"
    if key == "enchanting_table_book":
        return book(ref), "tooled leather cover and inked leaves"
    if family == "bell" or family == "copper_golem" and "eyes" not in name:
        return material_zones(ref, "copper", 11), "hand-worked casting on original sculpted UVs"
    if key in ("shield_base", "shield_base_nopattern", "banner_base", "trident"):
        field = {"trident": "pewter", "banner_base": "linen"}.get(key, "oak")
        return material_zones(ref, field, 7), "material surface on native held or patterned geometry"
    return None, None


def build_special(out, van):
    from build import save
    plain_ref = van.image(ENTITY + "decorated_pot/decorated_pot_side.png")
    audit = []
    retained = {"banner": "dye mask", "shield": "dye mask", "shulker": "separately painted shell and head",
                "conduit": "registered animated eye, cage and nautilus shell",
                "end_crystal": "translucent crystals and animated beam"}
    for path in sorted(van.names):
        if not path.startswith(ENTITY) or not path.endswith(".png"):
            continue
        key = path[len(ENTITY):-4]
        ref = van.image(path)
        im, method = special_image(key, ref, plain_ref)
        if im is not None:
            save(im, out / path)
        elif key.split("/")[0] in retained:
            method = retained[key.split("/")[0]]
        if method:
            audit.append((path, "painted" if im is not None else "retained", method))
    with (HERE / "r3-special-audit.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("resource", "decision", "treatment"))
        writer.writerows(audit)
    return {row[0]: row[2] for row in audit if row[1] == "painted"}


def verify_special(out, van):
    with (out / "authoring/r3-special-audit.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    painted = [r["resource"] for r in rows if r["decision"] == "painted"]
    for path in painted:
        ref = van.image(path)
        with Image.open(out / path) as sheet:
            actual = np.asarray(sheet.convert("RGBA"))[:, :, 3]
        assert np.array_equal(actual, np.repeat(np.repeat(np.asarray(ref)[:, :, 3], 4, 0), 4, 1)), path
    def pixels(path):
        return np.asarray(Image.open(out / (ENTITY + path + ".png")).convert("RGBA"))
    for key in ("normal", "trapped", "copper", "copper_exposed", "copper_weathered", "copper_oxidized"):
        left, right = (pixels("chest/" + key + side) for side in ("_left", "_right"))
        for x, y, w, h in ((14, 0, 15, 14), (14, 14, 15, 5), (43, 14, 15, 5),
                           (14, 33, 15, 10), (43, 33, 15, 10)):
            assert np.array_equal(left[4*y:4*(y+h), 4*x], right[4*y:4*(y+h), 4*(x+w)-1]), key
    beds = sorted((out / (ENTITY + "bed")).glob("*.png"))
    pillows, blankets = set(), set()
    for path in beds:
        face = pixels("bed/" + path.stem)
        pillows.add(face[28:49, 28:75].tobytes())
        blankets.add(face[120:161, 28:75].tobytes())
    assert len(beds) == 16 and len(pillows) == 1 and len(blankets) == 16
    assert len({pixels("decorated_pot/" + p.stem).tobytes() for p in
                (out / (ENTITY + "decorated_pot")).glob("*_pattern.png")}) == 23
    return {"reviewed_uv_sheets": len(rows), "painted_uv_sheets": len(painted), "double_chest_join_checks": 30}
