"""
01_descargar_internet.py — Proyecto BASUR-IA
Descarga imágenes de Open Food Facts (productos México) + Bing (icrawler)
para las 15 subclases, elimina corruptas/duplicadas (phash) y redimensiona
a max 640px (JPEG q=85) para ahorrar espacio en disco.
"""

import io
import logging
import os
import time
from pathlib import Path

import imagehash
import requests
from icrawler.builtin import BingImageCrawler
from PIL import Image

# Silenciar logs excesivos de icrawler
logging.getLogger("icrawler").setLevel(logging.ERROR)

BASE_DIR = Path(__file__).resolve().parent.parent / "datasets" / "02_raw_internet"
HEADERS = {"User-Agent": "BASUR-IA-UniversityProject/1.0 (academic research)"}

# Consultas para Open Food Facts (filtradas a México)
OFF_QUERIES = {
    "01_pet_transparente": [
        "coca cola 600ml",
        "bonafont agua",
        "ciel agua",
        "epura agua",
    ],
    "02_pet_color": [
        "sprite 600ml",
        "sidral mundet",
        "powerade",
        "7up",
    ],
    "03_lata_aluminio": [
        "coca cola lata",
        "pepsi lata",
        "volt energia",
        "monster energy",
        "jumex lata",
    ],
    "08_envolturas_y_bolsas": [
        "cheetos",
        "sabritas",
        "doritos",
        "takis",
        "ruffles",
    ],
    "09_unicel": [
        "maruchan instant lunch",
    ],
    "10_envases_mixtos": [
        "jugo boing",
        "jumex tetra",
        "del valle jugo",
        "yakult",
        "leche lala",
    ],
}

# Consultas afinadas para Bing (icrawler) — (query, max_num)
BING_QUERIES = {
    "01_pet_transparente": [
        ("botella pet transparente vacia aplastada", 35),
        ("botella coca cola 600ml vacia", 30),
        ("botella agua bonafont ciel plastico", 30),
    ],
    "02_pet_color": [
        ("botella plastico verde sprite vacia aplastada", 35),
        ("botella pet verde azul reciclaje", 35),
        ("botella powerade gatorade plastico", 25),
    ],
    "03_lata_aluminio": [
        ("lata refresco aluminio aplastada reciclaje", 35),
        ("lata coca cola pepsi aluminio", 25),
        ("lata bebida energetica volt monster vive100", 25),
    ],
    "04_papel_limpio": [
        ("hoja de libreta arrugada papel", 30),
        ("ticket de compra papel termico", 25),
        ("post it notas papel", 25),
        ("bolsa de papel kraft limpia", 25),
    ],
    "05_carton_limpio": [
        ("caja de carton desarmada reciclaje", 30),
        ("papel cascaron hoja carton", 25),
        ("pedazos de carton corrugado", 25),
    ],
    "06_fruta_y_comida": [
        ("cascara de platano basura organica", 25),
        ("cascara de naranja mandarina", 25),
        ("corazon de manzana mordida", 25),
        ("cascara de pera fruta organica", 20),
    ],
    "07_hoja_tamal_madera": [
        ("hoja de tamal usada totomoxtle", 35),
        ("corn husk dry single leaf", 35),
        ("palitos de paleta madera usados", 30),
        ("agitador de madera cafe desechable", 25),
    ],
    "08_envolturas_y_bolsas": [
        ("bolsa sabritas cheetos vacia arrugada", 30),
        ("envoltura de dulce caramelo vacia", 25),
        ("sobrecitos de catsup salsa azucar", 25),
        ("bola de papel aluminio arrugado", 25),
        ("bolsa de plastico supermercado arrugada", 25),
    ],
    "09_unicel": [
        ("vaso maruchan instant lunch vacio", 35),
        ("plato de unicel desechable", 30),
        ("contenedor de unicel comida para llevar", 30),
        ("vaso de unicel desechable", 25),
    ],
    "10_envases_mixtos": [
        ("envase tetra pak aplastado reciclaje", 30),
        ("vaso desechable de cafe carton con tapa", 35),
        ("botella yakult vacia", 30),
        ("jugo boing 250ml tetra pak", 25),
    ],
    "11_plastico_desechable": [
        ("cucharas tenedores plastico desechables", 30),
        ("popotes de plastico desechables", 25),
        ("taparroscas de plastico reciclaje", 30),
        ("contenedor plastico transparente comida clamshell", 25),
        ("vaso de plastico transparente desechable", 25),
    ],
    "12_papel_sucio_sanitario": [
        ("cubrebocas desechable tirado basura", 35),
        ("servilleta de papel arrugada usada", 35),
        ("panuelo desechable kleenex arrugado", 30),
        ("caja de pizza con grasa usada", 25),
    ],
    "13_papeleria_varios": [
        ("lapicero boligrafo bic plastico", 30),
        ("corrector liquido cinta papeleria", 25),
        ("sacapuntas plastico escolar", 25),
        ("globo de latex desinflado roto", 30),
        ("cinta adhesiva diurex bolita", 25),
    ],
    "14_electronica": [
        ("placa arduino uno nano electronica", 30),
        ("modulo puente h l298n", 25),
        ("cables usb rotos basura electronica", 30),
        ("audifonos rotos descompuestos", 25),
        ("resistencias leds componentes electronicos", 25),
    ],
    "15_aerosol_metal": [
        ("lata de espuma para fiesta aerosol", 35),
        ("lata aerosol desodorante vacia", 35),
        ("lata aerosol pintura spray usada", 35),
    ],
}


def download_open_food_facts(subclass: str, terms: list[str], out_dir: Path, max_per_term: int = 12) -> int:
    saved = 0
    seen_urls = set()
    for term in terms:
        try:
            url = "https://world.openfoodfacts.org/cgi/search.pl"
            params = {
                "search_terms": term,
                "tagtype_0": "countries",
                "tag_contains_0": "contains",
                "tag_0": "mexico",
                "json": 1,
                "page_size": max_per_term * 2,
                "fields": "code,image_front_url,image_url",
            }
            resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            products = resp.json().get("products", [])
            term_saved = 0
            for p in products:
                if term_saved >= max_per_term:
                    break
                img_url = p.get("image_front_url") or p.get("image_url")
                if not img_url or img_url in seen_urls:
                    continue
                seen_urls.add(img_url)
                try:
                    img_resp = requests.get(img_url, headers=HEADERS, timeout=10)
                    if img_resp.status_code != 200:
                        continue
                    img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                    if min(img.size) < 100:
                        continue
                    img.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    code = p.get("code", f"{int(time.time()*1000)}")
                    out_path = out_dir / f"off_{code}.jpg"
                    img.save(out_path, "JPEG", quality=85)
                    saved += 1
                    term_saved += 1
                except Exception:
                    continue
        except Exception:
            continue
    return saved


def download_bing(subclass: str, queries: list[tuple[str, int]], out_dir: Path) -> None:
    for query, max_num in queries:
        try:
            crawler = BingImageCrawler(
                feeder_threads=1,
                parser_threads=2,
                downloader_threads=4,
                storage={"root_dir": str(out_dir)},
                log_level=logging.ERROR,
            )
            crawler.crawl(
                keyword=query,
                filters={"type": "photo"},
                max_num=max_num,
                file_idx_offset="auto",
            )
        except Exception as e:
            print(f"  [Aviso Bing] Error en '{query}': {e}")


def clean_and_deduplicate(folder: Path, max_side: int = 640, hash_thresh: int = 4) -> tuple[int, int, float]:
    """Valida, redimensiona a JPEG max 640px y elimina duplicados perceptuales."""
    hashes: list[imagehash.ImageHash] = []
    kept = 0
    removed = 0
    total_bytes = 0

    files = sorted([p for p in folder.iterdir() if p.is_file()])
    for fpath in files:
        try:
            with Image.open(fpath) as im:
                im.load()
                if min(im.size) < 100:
                    fpath.unlink(missing_ok=True)
                    removed += 1
                    continue
                im_rgb = im.convert("RGB")
                ph = imagehash.phash(im_rgb)
                if any((ph - h) <= hash_thresh for h in hashes):
                    fpath.unlink(missing_ok=True)
                    removed += 1
                    continue
                hashes.append(ph)

                im_rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                new_path = fpath.with_suffix(".jpg")
                im_rgb.save(new_path, "JPEG", quality=85)
                if new_path != fpath:
                    fpath.unlink(missing_ok=True)
                kept += 1
                total_bytes += new_path.stat().st_size
        except Exception:
            fpath.unlink(missing_ok=True)
            removed += 1

    return kept, removed, total_bytes / (1024 * 1024)


def main():
    print("=== BASUR-IA: Descarga automatizada (Open Food Facts + Bing) ===\n")
    total_kept = 0
    total_mb = 0.0
    summary = []

    subclasses = sorted(BING_QUERIES.keys())
    for sc in subclasses:
        out_dir = BASE_DIR / sc
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"-> Procesando {sc} ...", flush=True)

        off_count = 0
        if sc in OFF_QUERIES:
            off_count = download_open_food_facts(sc, OFF_QUERIES[sc], out_dir)

        download_bing(sc, BING_QUERIES[sc], out_dir)
        kept, removed, mb = clean_and_deduplicate(out_dir)
        total_kept += kept
        total_mb += mb
        summary.append((sc, off_count, kept, removed, mb))
        print(f"   OK: {kept} limpias ({off_count} de OFF) | {removed} descartadas | {mb:.1f} MB", flush=True)

    print("\n=== RESUMEN FINAL ===")
    print(f"{'Subclase':<28} {'OFF':>5} {'Limpias':>8} {'Desc.':>6} {'MB':>7}")
    print("-" * 58)
    for sc, off_c, kept, rem, mb in summary:
        print(f"{sc:<28} {off_c:>5} {kept:>8} {rem:>6} {mb:>7.1f}")
    print("-" * 58)
    print(f"{'TOTAL':<28} {'':>5} {total_kept:>8} {'':>6} {total_mb:>7.1f} MB")


if __name__ == "__main__":
    main()
