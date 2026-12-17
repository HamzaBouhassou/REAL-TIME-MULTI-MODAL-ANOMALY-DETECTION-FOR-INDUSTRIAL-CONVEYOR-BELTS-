"""
test_blip.py : vérifie SI BLIP FONCTIONNE sur ton ordinateur, sans l'interface et sans le serveur.

Depuis le dossier appv2, venv activé :
    python test_blip.py
    python test_blip.py --video ..\\static_files\\demo_motion_stall.mp4 --frame 450

Il charge BLIP, regarde UNE image de la vidéo, affiche ce que BLIP en dit et le temps que ça prend.
Si ça ne marche pas, il affiche la cause exacte et la commande pour la réparer.
La première fois, BLIP se télécharge (environ 1 Go) : il faut internet et quelques minutes.
"""
import argparse
import sys
import time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="..\\static_files\\demo_motion_stall.mp4")
    ap.add_argument("--frame", type=int, default=450)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    if not ok:
        print(f"[ECHEC] Impossible de lire l'image {a.frame} de {a.video}. Vérifie le chemin de la vidéo (option --video).")
        return
    print(f"Image {a.frame} lue dans {a.video}")

    try:
        import torch
        import transformers
        from PIL import Image
        print(f"transformers {transformers.__version__} | torch {torch.__version__}")
    except Exception as e:
        print(f"[ECHEC] Bibliothèque manquante : {type(e).__name__}: {e}")
        print("        -> Répare avec :  python -m pip install -U transformers pillow")
        return

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    tries = [("BLIP-VQA (répond à une question)", "vqa"), ("BLIP-légende (décrit l'image)", "caption")]
    for label, mode in tries:
        print(f"\n--- Essai : {label} ---")
        t = time.time()
        try:
            if mode == "vqa":
                try:
                    from transformers import BlipForQuestionAnswering, BlipProcessor
                except ImportError:
                    from transformers.models.blip.modeling_blip import BlipForQuestionAnswering
                    from transformers.models.blip.processing_blip import BlipProcessor
                mid = "Salesforce/blip-vqa-base"
                proc, model = BlipProcessor.from_pretrained(mid), BlipForQuestionAnswering.from_pretrained(mid).eval()
                inp = proc(img, "What abnormal object or damage is visible on the conveyor belt?", return_tensors="pt")
            else:
                from transformers import BlipForConditionalGeneration, BlipProcessor
                mid = "Salesforce/blip-image-captioning-base"
                proc, model = BlipProcessor.from_pretrained(mid), BlipForConditionalGeneration.from_pretrained(mid).eval()
                inp = proc(images=img, text="a conveyor belt with", return_tensors="pt")
            print(f"    chargé en {time.time() - t:.0f} s")
            t = time.time()
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=20)
            print(f"[OK] Réponse de BLIP : « {proc.decode(out[0], skip_special_tokens=True)} »  (calculée en {time.time() - t:.1f} s)")
            print("\nBLIP FONCTIONNE sur cet ordinateur. Dans le tableau de bord, coche « BLIP » : la carte P4 doit passer à « actif ».")
            return
        except Exception as e:
            print(f"[ECHEC] {type(e).__name__}: {str(e)[:300]}")
    print("\nAucun des deux modes n'a marché. Causes les plus fréquentes :")
    print("  1. Pas d'internet au premier lancement (le modèle se télécharge) ;")
    print("  2. Version de transformers incompatible : essaie  python -m pip install -U transformers  (ou  \"transformers<5\") ;")
    print("  3. Mémoire insuffisante : ferme les autres applications (BLIP a besoin d'environ 2 Go).")
    print("Dans ce cas, le reste du système fonctionne sans BLIP : décoche simplement la case dans l'interface.")


if __name__ == "__main__":
    main()
