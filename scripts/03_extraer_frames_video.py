"""
03_extraer_frames_video.py — Proyecto BASUR-IA
Extrae frames espaciados uniformemente de los videos propios colocados en:
  datasets/03_raw_propio/<subclase>/*.mp4 (o .mov, .avi, .mkv, .webm)

Cada video se trata como UN objeto fisico distinto y sus frames se guardan como:
  obj_<nombre_video>_frame_001.jpg ... obj_<nombre_video>_frame_012.jpg
De esta forma, 02_unificar_dataset.py mantiene todos los frames del mismo objeto
en el mismo split (train o val o test) sin fuga de datos (data leakage).

Uso:
  python scripts/03_extraer_frames_video.py
  python scripts/03_extraer_frames_video.py --frames 15
"""

import argparse
import re
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
RAW_PROPIO = Path(__file__).resolve().parent.parent / "datasets" / "03_raw_propio"


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()[:32]


def extract_frames_from_video(video_path: Path, n_frames: int = 12, max_side: int = 640) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [Error] No se pudo abrir: {video_path.name}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0

    # Evitar el primer y ultimo 5% del video (mano entrando/saliendo)
    start_f = int(total * 0.05)
    end_f = max(start_f + 1, int(total * 0.95))
    span = end_f - start_f
    step = max(1, span // n_frames)
    indices = [start_f + i * step for i in range(n_frames) if (start_f + i * step) < end_f]

    obj_id = slugify(video_path.stem)
    saved = 0
    for idx_i, frame_no in enumerate(indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        out_path = video_path.parent / f"obj_{obj_id}_frame_{idx_i:03d}.jpg"
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser(description="Extrae frames de videos en 03_raw_propio")
    parser.add_argument("--frames", type=int, default=12, help="Frames por video (default: 12)")
    args = parser.parse_args()

    print(f"=== BASUR-IA: Extraccion de frames ({args.frames} por video) ===\n")
    total_videos = 0
    total_frames = 0

    for sc_dir in sorted(RAW_PROPIO.iterdir()):
        if not sc_dir.is_dir():
            continue
        videos = [p for p in sorted(sc_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        if not videos:
            continue
        sc_saved = 0
        for v in videos:
            n = extract_frames_from_video(v, n_frames=args.frames)
            sc_saved += n
            total_videos += 1
            total_frames += n
        print(f"  {sc_dir.name:<28} {len(videos):>3} videos -> {sc_saved:>4} frames")

    if total_videos == 0:
        print("No se encontraron videos en datasets/03_raw_propio/<subclase>/.")
        print("Coloca ahi tus videos (.mp4/.mov) y vuelve a ejecutar este script.")
    else:
        print(f"\nListo: {total_videos} videos procesados -> {total_frames} frames guardados.")
        print("Ahora puedes volver a correr: python scripts/02_unificar_dataset.py")


if __name__ == "__main__":
    main()
