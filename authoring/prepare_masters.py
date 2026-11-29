"""Prepare the editable 128px terrain studies and the native 64px inventory illustrations."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE / "plates.json").read_text(encoding="utf8"))

def square_cell(image, i):
    x, y = i % 3, i // 3
    return image.crop((round(x*image.width/3), round(y*image.height/3),
                       round((x+1)*image.width/3), round((y+1)*image.height/3)))

def inventory_slot(piece, original):
    a = np.array(piece.convert("RGBA"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((a[:,:,3] > 64).astype("uint8"), 8)
    biggest = max(stats[1:, cv2.CC_STAT_AREA])
    keep = [i for i in range(1,count) if stats[i, cv2.CC_STAT_AREA] >= max(30,biggest*.035)]
    mask = cv2.dilate(np.isin(labels,keep).astype("uint8"), np.ones((3,3),np.uint8))
    a[:,:,3] *= mask
    piece = Image.fromarray(a)
    piece = piece.crop(piece.getchannel("A").point(lambda x:255 if x>90 else 0).getbbox())
    b = original.convert("RGBA").getchannel("A").point(lambda x:255 if x>80 else 0).getbbox()
    box = tuple(int(v*4) for v in b)
    piece = piece.resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS)
    a=np.array(piece); a[:,:,3] = np.where(a[:,:,3]>=115,255,0);a[a[:,:,3]==0]=0
    out=Image.new("RGBA",(64,64));out.paste(Image.fromarray(a),box[:2])
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("plates",type=Path);ap.add_argument("source",type=Path);ap.add_argument("study_zip",type=Path);args=ap.parse_args()
    dest=HERE/"masters";dest.mkdir(exist_ok=True)
    for group,keys in plan["terrain"].items():
        image=Image.open(args.plates/(group+".png")).convert("RGB")
        for i,key in enumerate(keys):
            cell=square_cell(image,i);cell=cell.crop((3,3,cell.width-3,cell.height-3))
            cell.resize((128,128),Image.Resampling.LANCZOS).save(dest/(key+".png"))
    items=dest/"items";items.mkdir(exist_ok=True)
    for group,keys in plan["items"].items():
        image=Image.open(args.plates/(group+".png"))
        for i,key in enumerate(keys):
            original=Image.open(args.source/"assets/minecraft/textures/item"/(key+".png"))
            inventory_slot(square_cell(image,i),original).save(items/(key+".png"))
    with zipfile.ZipFile(args.study_zip) as studies:
        for prefix,slug in [("hearth","01-hearthland"),("honey","03-honey-limestone")]:
            for key in ["oak_planks","oak_log","oak_log_top","dirt","grass_block_top","stone","sandstone"]:
                path="textures/"+slug+"/"+key+".png"
                if path in studies.namelist():
                    (dest/(prefix+"_"+key+".png")).write_bytes(studies.read(path))

if __name__=="__main__":main()
