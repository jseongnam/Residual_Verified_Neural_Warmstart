#!/usr/bin/env python3
"""Bundle review evidence without large datasets or checkpoints."""
import argparse
from pathlib import Path
import zipfile

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('R2_1_results.zip'))
    p.add_argument('--include-predictions',action='store_true');a=p.parse_args()
    if not (a.root/'DONE.json').exists():p.error('Run is incomplete: DONE.json is missing.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED) as z:
        for f in a.root.rglob('*'):
            if not f.is_file():continue
            rel=f.relative_to(a.root)
            if rel.parts[0]=='data' or f.suffix=='.pt':continue
            if f.suffix=='.npz' and not a.include_predictions:continue
            if f.suffix in {'.json','.csv','.md','.log','.npz'}:z.write(f,rel)
    print(a.out.resolve())

if __name__=='__main__':main()
