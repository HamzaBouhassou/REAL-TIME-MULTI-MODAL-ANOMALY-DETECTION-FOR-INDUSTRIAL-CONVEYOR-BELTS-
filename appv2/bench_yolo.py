"""
bench_yolo.py : mesure la vitesse de tes modèles SUR TON PC (processeur), pour savoir ce qui est possible en démonstration.

A placer dans appv2/ (à côté de wtconv_sd.py). Depuis le dossier appv2, venv activé :
    python bench_yolo.py
    python bench_yolo.py --video ..\\static_files\\demo.mp4 --openvino

Il mesure chaque modèle à 3 tailles d'image (640, 480, 416) et affiche millisecondes et images par seconde.
Avec --openvino il essaie aussi la version exportée OpenVINO (conçue pour les processeurs Intel).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtconv_sd  # noqa: E402,F401
from ultralytics import YOLO  # noqa: E402


def get_frame(video):
    if video and os.path.exists(video):
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
        ok, fr = cap.read()
        cap.release()
        if ok:
            return fr
    return (np.random.rand(720, 1280, 3) * 255).astype("uint8")


def bench(model, frame, imgsz, n=12):
    model(frame, imgsz=imgsz, verbose=False)            # préchauffage
    t = time.time()
    for _ in range(n):
        model(frame, imgsz=imgsz, verbose=False)
    return (time.time() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models/base.pt,models/both.pt")
    ap.add_argument("--video", default="")
    ap.add_argument("--openvino", action="store_true")
    a = ap.parse_args()

    frame = get_frame(a.video)
    print(f"image de test : {frame.shape[1]}x{frame.shape[0]} | processeur seul\n")
    print(f"{'modèle':26s} {'taille':>7s} {'ms/image':>10s} {'images/s':>10s}")
    for path in a.models.split(","):
        if not os.path.exists(path):
            print(f"{path:26s} introuvable")
            continue
        m = YOLO(path)
        for sz in (640, 480, 416):
            ms = bench(m, frame, sz)
            print(f"{os.path.basename(path):26s} {sz:7d} {ms:10.0f} {1000 / ms:10.1f}", flush=True)
        if a.openvino:
            try:
                exported = m.export(format="openvino", imgsz=480, half=False, verbose=False)
                mo = YOLO(exported, task="detect")
                ms = bench(mo, frame, 480)
                print(f"{os.path.basename(path) + ' (OpenVINO)':26s} {480:7d} {ms:10.0f} {1000 / ms:10.1f}", flush=True)
            except Exception as e:
                print(f"{os.path.basename(path)} : export OpenVINO impossible ({str(e)[:160]})")


if __name__ == "__main__":
    main()
