"""Make the standalone client ZIP. Only the game-facing resources belong in it."""
import argparse
import os
import re
import zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
def package(out):
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(out.suffix+".part")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for p in [HERE/"pack.mcmeta",HERE/"pack.png"]+sorted((HERE/"assets").rglob("*")):
            if not p.is_file():continue
            name=p.relative_to(HERE).as_posix()
            assert re.fullmatch(r"[a-z0-9_./-]+",name), name
            entry=zipfile.ZipInfo(name,(2025,12,9,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(entry,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    os.replace(tmp,out)
    print(out, out.stat().st_size)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path);package(ap.parse_args().output)
