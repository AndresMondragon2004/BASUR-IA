# BASUR-IA — Clasificador Inteligente de Residuos Universitarios

Sistema de visión por computadora de bajo costo para la clasificación automática de residuos en entornos universitarios mediante una arquitectura de **15 subclases visuales mapeadas a 6 contenedores físicos**.

## Arquitectura de Clasificación (15 subclases → 6 botes)

| Bote destino | Subclases entrenadas |
| :--- | :--- |
| **1. PET** | `01_pet_transparente`, `02_pet_color` |
| **2. Latas** | `03_lata_aluminio` |
| **3. Papel** *(seco y limpio)* | `04_papel_limpio`, `05_carton_limpio` |
| **4. Orgánica** | `06_fruta_y_comida`, `07_hoja_tamal_madera` |
| **5. Inorgánica** | `08_envolturas_y_bolsas`, `09_unicel`, `10_envases_mixtos`, `11_plastico_desechable`, `12_papel_sucio_sanitario`, `13_papeleria_varios` |
| **6. Otros / Desconocidos** | `14_electronica`, `15_aerosol_metal` + *cualquier objeto con confianza < 65% (rechazo seguro para evitar contaminación)* |

El mapeo oficial se encuentra en `datasets/04_procesado/mapeo_botes.json` (editable sin reentrenar el modelo).

## Resultados actuales (`v2` — `YOLO11s-cls`)

Evaluado sobre un conjunto de prueba independiente de **1,318 imágenes** (dataset total balanceado de **13,120 imágenes**):
- **Precisión Top-1 (15 subclases):** `91.43%` (Macro F1: `91.6%`)
- **Precisión en 6 botes (umbral de rechazo 0.65):** `92.26%` (Weighted Precision: `93.2%`)
- **Pureza en los 5 botes principales:** `~97.0%` (solo 40 errores reales de contaminación en 1,318 pruebas)
- **Velocidad de inferencia en CPU (laptop):** `~23–35 ms` por imagen (~30 FPS)

## Estructura del Proyecto

```text
BASUR-IA/
├── datasets/
│   ├── 01_raw_public/      # Datasets públicos descargados (ignorado en Git)
│   ├── 02_raw_internet/    # Imágenes depuradas de marcas locales (ignorado en Git)
│   ├── 03_raw_propio/      # Videos/frames capturados en campus (ignorado en Git)
│   └── 04_procesado/       # Dataset balanceado train/val/test + mapeo_botes.json
├── scripts/
│   ├── 01_descargar_internet.py          # Descarga Open Food Facts (MX) + Bing + phash
│   ├── 02_unificar_dataset.py            # Unificación, recortes COCO y balanceo
│   ├── 03_extraer_frames_video.py        # Extracción de frames por objeto (sin data leakage)
│   ├── 04_probar_webcam.py               # Prueba en vivo con control de brillo/exposición
│   ├── auditar_datasets.py               # Auditoría de conteos y clases
│   └── BASUR_IA_Entrenamiento_Colab.ipynb# Notebook de entrenamiento GPU en Google Colab
├── modelos/                # Pesos best.pt / best.onnx (ignorados en Git)
└── docs/                   # Documentación y propuesta institucional
```

## Uso rápido

```bash
pip install -r requirements.txt

# 1. Extraer frames de videos propios en datasets/03_raw_propio/<subclase>/
python scripts/03_extraer_frames_video.py --frames 20

# 2. Unificar y balancear dataset en datasets/04_procesado/
python scripts/02_unificar_dataset.py

# 3. Entrenar en Google Colab con scripts/BASUR_IA_Entrenamiento_Colab.ipynb

# 4. Probar en vivo con webcam (colocando best.pt o best.onnx en modelos/)
python scripts/04_probar_webcam.py
```
