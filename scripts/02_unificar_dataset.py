"""
02_unificar_dataset.py — Proyecto BASUR-IA
Unifica y balancea:
  - 03_raw_propio (100% prioridad maxima, agrupado por objeto para evitar data leakage)
  - 02_raw_internet (100% prioridad alta, marcas mexicanas depuradas)
  - 01_raw_public (muestreo balanceado entre fuentes y recortes COCO de Roboflow)

Salida: datasets/04_procesado/{train,val,test}/<subclase>/*.jpg (max 384px, JPEG q=88)
        datasets/04_procesado/mapeo_botes.json
"""

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

SEED = 42
MAX_PER_CLASS = 900
MAX_SIDE = 384
JPEG_QUALITY = 88
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
PUB = DATASETS_DIR / "01_raw_public"
RAW_INT = DATASETS_DIR / "02_raw_internet"
RAW_PROPIO = DATASETS_DIR / "03_raw_propio"
OUT_DIR = DATASETS_DIR / "04_procesado"

# Mapeo oficial: 15 subclases -> 6 botes fisicos
MAPEO_BOTES = {
    "01_pet_transparente": "PET",
    "02_pet_color": "PET",
    "03_lata_aluminio": "Latas",
    "04_papel_limpio": "Papel",
    "05_carton_limpio": "Papel",
    "06_fruta_y_comida": "Organica",
    "07_hoja_tamal_madera": "Organica",
    "08_envolturas_y_bolsas": "Inorganica",
    "09_unicel": "Inorganica",
    "10_envases_mixtos": "Inorganica",
    "11_plastico_desechable": "Inorganica",
    "12_papel_sucio_sanitario": "Inorganica",
    "13_papeleria_varios": "Inorganica",
    "14_electronica": "Otros",
    "15_aerosol_metal": "Otros",
}

# Mapeo de carpetas exactas de 01_raw_public a cada subclase
# Cada entrada es (ruta_relativa_en_01_raw_public, etiqueta_fuente)
PUBLIC_FOLDER_SOURCES = {
    "01_pet_transparente": [
        ("WaRP/Warp-C/train_crops/bottle-transp", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-transp", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-transp-full", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-transp-full", "warp"),
        ("drinking_waste/Images_of_Waste/rawimgs/PET", "drinking"),
        ("household_waste/images/images/plastic_water_bottles", "household"),
        ("household_waste/images/images/plastic_soda_bottles", "household"),
    ],
    "02_pet_color": [
        ("WaRP/Warp-C/train_crops/bottle-blue", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-blue", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-blue-full", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-blue-full", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-green", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-green", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-green-full", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-green-full", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-dark", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-dark", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-dark-full", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-dark-full", "warp"),
    ],
    "03_lata_aluminio": [
        ("TrashBox/TrashBox_train_dataset_subfolders/metal/beverage cans", "trashbox"),
        ("WaRP/Warp-C/train_crops/cans", "warp"),
        ("WaRP/Warp-C/test_crops/cans", "warp"),
        ("drinking_waste/Images_of_Waste/rawimgs/AluCan", "drinking"),
        ("household_waste/images/images/aluminum_soda_cans", "household"),
    ],
    "04_papel_limpio": [
        ("TrashBox/TrashBox_train_dataset_subfolders/paper/paper", "trashbox"),
        ("TrashBox/TrashBox_train_dataset_subfolders/paper/news paper", "trashbox"),
        ("realwaste/realwaste-main/RealWaste/Paper", "realwaste"),
        ("household_waste/images/images/office_paper", "household"),
        ("household_waste/images/images/newspaper", "household"),
        ("household_waste/images/images/magazines", "household"),
    ],
    "05_carton_limpio": [
        ("TrashBox/TrashBox_train_dataset_subfolders/cardboard", "trashbox"),
        ("realwaste/realwaste-main/RealWaste/Cardboard", "realwaste"),
        ("household_waste/images/images/cardboard_boxes", "household"),
        ("household_waste/images/images/cardboard_packaging", "household"),
    ],
    "06_fruta_y_comida": [
        ("realwaste/realwaste-main/RealWaste/Food Organics", "realwaste"),
        ("household_waste/images/images/food_waste", "household"),
    ],
    "07_hoja_tamal_madera": [],
    "08_envolturas_y_bolsas": [
        ("TrashBox/TrashBox_train_dataset_subfolders/plastic/plastic bags", "trashbox"),
        ("household_waste/images/images/plastic_shopping_bags", "household"),
        ("household_waste/images/images/plastic_trash_bags", "household"),
    ],
    "09_unicel": [
        ("household_waste/images/images/styrofoam_cups", "household"),
        ("household_waste/images/images/styrofoam_food_containers", "household"),
    ],
    "10_envases_mixtos": [
        ("TrashBox/TrashBox_train_dataset_subfolders/paper/paper cups", "trashbox"),
        ("TrashBox/TrashBox_train_dataset_subfolders/paper/tetra pak", "trashbox"),
        ("WaRP/Warp-C/train_crops/juice-cardboard", "warp"),
        ("WaRP/Warp-C/test_crops/juice-cardboard", "warp"),
        ("WaRP/Warp-C/train_crops/milk-cardboard", "warp"),
        ("WaRP/Warp-C/test_crops/milk-cardboard", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-yogurt", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-yogurt", "warp"),
        ("WaRP/Warp-C/train_crops/bottle-milk", "warp"),
        ("WaRP/Warp-C/test_crops/bottle-milk", "warp"),
        ("household_waste/images/images/paper_cups", "household"),
    ],
    "11_plastico_desechable": [
        ("TrashBox/TrashBox_train_dataset_subfolders/plastic/plastic cups", "trashbox"),
        ("TrashBox/TrashBox_train_dataset_subfolders/plastic/plastic containers", "trashbox"),
        ("household_waste/images/images/disposable_plastic_cutlery", "household"),
        ("household_waste/images/images/plastic_cup_lids", "household"),
        ("household_waste/images/images/plastic_straws", "household"),
        ("household_waste/images/images/plastic_food_containers", "household"),
    ],
    "12_papel_sucio_sanitario": [
        ("TrashBox/TrashBox_train_dataset_subfolders/medical/masks", "trashbox"),
    ],
    "13_papeleria_varios": [],
    "14_electronica": [
        ("TrashBox/TrashBox_train_dataset_subfolders/e-waste/electrical cables", "trashbox"),
        ("TrashBox/TrashBox_train_dataset_subfolders/e-waste/electronic chips", "trashbox"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/Cable", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/PCB", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/LED", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/Resistor", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/Capacitor", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/Headphone", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/IC", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/Diode", "etid"),
        ("ETID-v2/E-Tadweer Image Dataset Version 2 (ETID-v2)/ETID_v2/Transistor", "etid"),
    ],
    "15_aerosol_metal": [
        ("TrashBox/TrashBox_train_dataset_subfolders/metal/spray cans", "trashbox"),
        ("household_waste/images/images/aerosol_cans", "household"),
    ],
}

# Recortes COCO desde carpetas de Roboflow:
# carpeta_en_01_raw_public -> { categoria_coco: (subclase, limite_opcional) }
ROBOFLOW_DATASETS_MAP = {
    "roboflow_trash": {
        "Plastic bag wrapper": ("08_envolturas_y_bolsas", None),
        "Bottle cap": ("11_plastico_desechable", None),
        "Straw": ("11_plastico_desechable", None),
        "Lid": ("11_plastico_desechable", None),
    },
    "rf_waste_segregation": {
        "Popsicle-Stick": ("07_hoja_tamal_madera", 250),
        "Used-Paper": ("12_papel_sucio_sanitario", 300),
    },
    "rf_tableware": {
        "dirty chopsticks": ("07_hoja_tamal_madera", 100),
        "soiled napkin": ("12_papel_sucio_sanitario", 300),
    },
    "rf_pen": {
        "pen": ("13_papeleria_varios", 200),
        "pencil_sharpener": ("13_papeleria_varios", 120),
        "correction_tape": ("13_papeleria_varios", 120),
        "post_it": ("04_papel_limpio", 100),
    },
    "rf_correction_tape": {
        "Correction-tape": ("13_papeleria_varios", 200),
    },
    "rf_stationary_item_detector": {
        "pen": ("13_papeleria_varios", 130),
        "sharpener": ("13_papeleria_varios", 140),
        "tape": ("13_papeleria_varios", 94),
    },
    "rf_adhesive_tape": {
        "Adhesive-Tape": ("13_papeleria_varios", 200),
    },
}


def find_folder(rel_path: str) -> list[Path]:
    """Busca la ruta exacta o la ultima subcarpeta si hay niveles extra al descomprimir."""
    direct = PUB / rel_path
    if direct.exists():
        return [direct]
    # Fallback: buscar por los ultimos 2 segmentos dentro del dataset raiz
    parts = Path(rel_path).parts
    ds_root = PUB / parts[0]
    if not ds_root.exists():
        return []
    target_name = parts[-1]
    parent_name = parts[-2] if len(parts) >= 2 else None
    matches = []
    for p in ds_root.rglob(target_name):
        if p.is_dir():
            if parent_name is None or p.parent.name == parent_name or parent_name in p.parts:
                matches.append(p)
    return matches


def list_images(folder: Path) -> list[Path]:
    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMG_EXTS
        and "__MACOSX" not in p.parts
        and not p.name.startswith("._")
    ]


def win_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) > 240 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def collect_roboflow_crops(rng: random.Random) -> dict[str, list[list[dict]]]:
    """Devuelve grupos balanceables de recortes COCO por subclase desde todas las carpetas Roboflow."""
    crops_by_sc: dict[str, list[list[dict]]] = defaultdict(list)
    for ds_name, cat_map in ROBOFLOW_DATASETS_MAP.items():
        rf_dir = PUB / ds_name
        if not rf_dir.exists():
            continue
        per_cat: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for jf in sorted(rf_dir.rglob("*coco.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            cats = {c["id"]: c["name"] for c in data.get("categories", [])}
            imgs = {im["id"]: im["file_name"] for im in data.get("images", [])}
            for ann in data.get("annotations", []):
                cname = cats.get(ann["category_id"])
                if cname not in cat_map:
                    continue
                sc, _limit = cat_map[cname]
                x, y, w, h = ann.get("bbox", [0, 0, 0, 0])
                if w < 40 or h < 40:
                    continue
                img_path = jf.parent / imgs.get(ann["image_id"], "")
                if Path(win_path(img_path)).exists():
                    per_cat[(sc, cname)].append({
                        "path": img_path,
                        "source": ds_name[:12],
                        "name": f"{ds_name[:8]}_{ann['id']}",
                        "bbox": (int(x), int(y), int(w), int(h)),
                    })
        for (sc, cname), items in per_cat.items():
            rng.shuffle(items)
            _sc, limit = cat_map[cname]
            if limit is not None:
                items = items[:limit]
            if items:
                crops_by_sc[sc].append(items)
    return crops_by_sc


def balanced_sample_groups(groups: list[list], limit: int, rng: random.Random) -> list:
    """Muestrea de forma equilibrada entre multiples listas (subcarpetas/fuentes) hasta limit."""
    pools = [list(g) for g in groups if g]
    for p in pools:
        rng.shuffle(p)
    selected = []
    while pools and len(selected) < limit:
        next_pools = []
        for p in pools:
            if len(selected) >= limit:
                break
            if p:
                selected.append(p.pop())
            if p:
                next_pools.append(p)
        pools = next_pools
    return selected


def get_group_key(item: dict) -> str:
    """Agrupa frames del mismo objeto (obj_<id>_frame_XX) para evitar data leakage."""
    name = item["name"]
    if item["source"] == "propio" and name.startswith("obj_"):
        parts = name.split("_frame_")
        return parts[0]
    return f"{item['source']}_{name}"


def save_item(item: dict, dst_path: Path) -> bool:
    try:
        with Image.open(win_path(item["path"])) as im:
            if im.mode == "P":
                im = im.convert("RGBA")
            im = im.convert("RGB")
            if item.get("bbox") is not None:
                x, y, w, h = item["bbox"]
                iw, ih = im.size
                # Margen ligero de 8%
                mx, my = int(w * 0.08), int(h * 0.08)
                x1 = max(0, x - mx)
                y1 = max(0, y - my)
                x2 = min(iw, x + w + mx)
                y2 = min(ih, y + h + my)
                if (x2 - x1) < 40 or (y2 - y1) < 40:
                    return False
                im = im.crop((x1, y1, x2, y2))
            if min(im.size) < 40:
                return False
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            im.save(dst_path, "JPEG", quality=JPEG_QUALITY)
        return True
    except Exception:
        return False


def split_by_groups(items: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """Divide en train (80%), val (10%), test (10%) sin mezclar el mismo objeto."""
    grouped = defaultdict(list)
    for it in items:
        grouped[get_group_key(it)].append(it)
    keys = list(grouped.keys())
    rng.shuffle(keys)

    n = len(items)
    n_test = max(1, int(n * 0.10)) if n >= 10 else 0
    n_val = max(1, int(n * 0.10)) if n >= 10 else 0

    splits = {"train": [], "val": [], "test": []}
    for k in keys:
        grp = grouped[k]
        if len(splits["test"]) < n_test:
            splits["test"].extend(grp)
        elif len(splits["val"]) < n_val:
            splits["val"].extend(grp)
        else:
            splits["train"].extend(grp)
    return splits


def main():
    rng = random.Random(SEED)
    print("=== BASUR-IA: Unificacion y Balanceo hacia 04_procesado ===\n")

    # Limpiar 04_procesado antes de reconstruir
    for sp in ("train", "val", "test"):
        sp_dir = OUT_DIR / sp
        if sp_dir.exists():
            shutil.rmtree(sp_dir)
        sp_dir.mkdir(parents=True, exist_ok=True)

    rf_crops = collect_roboflow_crops(rng)
    summary = []
    total_bytes = 0

    for sc in sorted(MAPEO_BOTES.keys()):
        # 1. Prioridad maxima: 03_raw_propio (todas las imagenes)
        propio_dir = RAW_PROPIO / sc
        propio_items = []
        if propio_dir.exists():
            for p in sorted(list_images(propio_dir)):
                propio_items.append({"path": p, "source": "propio", "name": p.stem, "bbox": None})

        # 2. Prioridad alta: 02_raw_internet (todas las depuradas)
        int_dir = RAW_INT / sc
        int_items = []
        if int_dir.exists():
            for p in sorted(list_images(int_dir)):
                int_items.append({"path": p, "source": "internet", "name": p.stem, "bbox": None})

        # 3. Relleno balanceado desde 01_raw_public hasta MAX_PER_CLASS
        remaining = max(0, MAX_PER_CLASS - len(propio_items) - len(int_items))
        pub_groups = []
        for rel_path, tag in PUBLIC_FOLDER_SOURCES.get(sc, []):
            found_dirs = find_folder(rel_path)
            imgs = []
            for fd in found_dirs:
                imgs.extend(list_images(fd))
            if imgs:
                pub_groups.append([
                    {"path": p, "source": tag, "name": f"{tag}_{idx}", "bbox": None}
                    for idx, p in enumerate(imgs)
                ])
        if sc in rf_crops and rf_crops[sc]:
            pub_groups.extend(rf_crops[sc])

        pub_items = balanced_sample_groups(pub_groups, remaining, rng) if remaining > 0 else []
        all_items = propio_items + int_items + pub_items
        splits = split_by_groups(all_items, rng)

        counts = {}
        for sp_name, sp_items in splits.items():
            sp_sc_dir = OUT_DIR / sp_name / sc
            sp_sc_dir.mkdir(parents=True, exist_ok=True)
            saved = 0
            for idx, it in enumerate(sp_items):
                dst = sp_sc_dir / f"{it['source']}_{idx:04d}_{it['name'][:28]}.jpg"
                if save_item(it, dst):
                    saved += 1
                    total_bytes += dst.stat().st_size
            counts[sp_name] = saved

        tot_sc = sum(counts.values())
        summary.append((sc, MAPEO_BOTES[sc], len(propio_items), len(int_items), counts["train"], counts["val"], counts["test"], tot_sc))
        print(f"  {sc:<26} -> train:{counts['train']:>4} | val:{counts['val']:>3} | test:{counts['test']:>3} | total:{tot_sc:>4}", flush=True)

    # Guardar mapeo oficial de 15 subclases -> 6 botes
    mapeo_path = OUT_DIR / "mapeo_botes.json"
    mapeo_path.write_text(json.dumps(MAPEO_BOTES, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RESUMEN FINAL DE 04_procesado ===")
    print(f"{'Subclase':<26} {'Bote':<11} {'Prop':>4} {'Int':>4} {'Train':>5} {'Val':>4} {'Test':>4} {'Total':>6}")
    print("-" * 72)
    t_tr = t_va = t_te = t_all = 0
    for sc, bote, pr, it, tr, va, te, tot in summary:
        t_tr += tr; t_va += va; t_te += te; t_all += tot
        print(f"{sc:<26} {bote:<11} {pr:>4} {it:>4} {tr:>5} {va:>4} {te:>4} {tot:>6}")
    print("-" * 72)
    print(f"{'TOTAL':<26} {'':<11} {'':>4} {'':>4} {t_tr:>5} {t_va:>4} {t_te:>4} {t_all:>6}")
    print(f"\nPeso total de 04_procesado: {total_bytes / (1024*1024):.1f} MB")
    print(f"Mapeo guardado en: {mapeo_path}")


if __name__ == "__main__":
    main()
