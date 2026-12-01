"""
auditar_datasets.py — Proyecto BASUR-IA
Inspecciona el conteo de 02_raw_internet y las clases reales en 01_raw_public.
"""

import json
from collections import Counter
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BASE = Path(__file__).resolve().parent.parent / "datasets"


def main():
    print("=== 1. CONTEO FINAL EN 02_raw_internet (DEPURADO) ===")
    raw_int = BASE / "02_raw_internet"
    tot_int = 0
    for d in sorted(raw_int.iterdir()):
        if d.is_dir():
            n = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
            tot_int += n
            print(f"  {d.name:<28} {n:>4}")
    print(f"  {'TOTAL 02_raw_internet':<28} {tot_int:>4}\n")

    pub = BASE / "01_raw_public"
    print("=== 2. CLASES Y CONTEOS EN 01_raw_public ===")

    # TrashBox
    tb = pub / "TrashBox" / "TrashBox_train_dataset_subfolders"
    if tb.exists():
        print("\n[TrashBox - subfolders]")
        for cat in sorted(tb.iterdir()):
            if cat.is_dir():
                subs = [s for s in sorted(cat.iterdir()) if s.is_dir()]
                if subs:
                    for s in subs:
                        n = sum(1 for f in s.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
                        print(f"  {cat.name}/{s.name:<30} {n:>5}")
                else:
                    n = sum(1 for f in cat.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
                    print(f"  {cat.name:<35} {n:>5}")

    # WaRP
    warp = pub / "WaRP"
    warp_c = list(warp.rglob("Warp-C"))
    if warp_c:
        print("\n[WaRP - Warp-C folders]")
        c = Counter()
        for p in warp_c[0].rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                c[p.parent.name] += 1
        for k, v in sorted(c.items()):
            print(f"  {k:<30} {v:>5}")

    # ETID-v2
    etid = pub / "ETID-v2"
    if etid.exists():
        print("\n[ETID-v2 - class folders]")
        c = Counter()
        for p in etid.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                c[p.parent.name] += 1
        for k, v in sorted(c.items()):
            print(f"  {k:<35} {v:>5}")

    # drinking_waste
    dw = pub / "drinking_waste"
    if dw.exists():
        print("\n[drinking_waste - structure]")
        for p in sorted(dw.rglob("*")):
            if p.is_dir():
                n = sum(1 for f in p.iterdir() if f.is_file())
                if n > 0:
                    print(f"  {p.relative_to(dw)} : {n} files")

    # SWiM3
    swim = pub / "SWiM3"
    if swim.exists():
        print("\n[SWiM3 - classes.txt / data.yaml]")
        for fname in ["classes.txt", "data.yaml"]:
            fp = swim / fname
            if fp.exists():
                print(f"--- {fname} ---")
                print(fp.read_text(encoding="utf-8", errors="ignore")[:600].strip())

    # roboflow_trash
    rf = pub / "roboflow_trash"
    if rf.exists():
        print("\n[roboflow_trash - COCO categories (all splits)]")
        ann_c = Counter()
        tot_imgs = 0
        for jf in sorted(rf.rglob("*coco.json")):
            data = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
            tot_imgs += len(data.get("images", []))
            cats = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
            for a in data.get("annotations", []):
                ann_c[cats.get(a["category_id"], "?")] += 1
        print(f"  Total imgs: {tot_imgs} | Total anns: {sum(ann_c.values())}")
        for k, v in ann_c.most_common():
            print(f"    {k:<32} {v:>5}")

    # DWSD
    dwsd = pub / "DWSD"
    if dwsd.exists():
        print("\n[DWSD - structure]")
        for p in sorted(dwsd.rglob("*")):
            if p.is_dir():
                n = sum(1 for f in p.iterdir() if f.is_file())
                if n > 0:
                    print(f"  {p.relative_to(dwsd)} : {n} files")
            elif p.suffix.lower() in {".json", ".txt", ".yaml", ".csv"}:
                print(f"  FILE: {p.relative_to(dwsd)}")


if __name__ == "__main__":
    main()
