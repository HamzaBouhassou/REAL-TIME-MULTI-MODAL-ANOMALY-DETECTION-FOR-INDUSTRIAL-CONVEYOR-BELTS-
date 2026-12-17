"""
pipeline_gpc.py : le système GPC v2 de bout en bout, sur une vidéo.

    P1 flux optique (Farnebäck)  -> arrêt de la bande
    P2 YOLO11 (modèle sd.pt)     -> défauts nommés, tous les N images, taille réduite pour le processeur
    P3 VAE v2                    -> écart à la normale (score local lissé)
    P4 BLIP (facultatif)         -> description en arrière-plan, uniquement sur événement
    Fusion                       -> JAM_CRITICAL > KNOWN_DEFECT > POTENTIAL_ANOMALY > NORMAL

A LANCER SUR TON PC, depuis le dossier appv2, venv activé. Exemple :
    python pipeline_gpc.py --video ..\\static_files\\conveyor_anomalies_v4_blocks.mp4 ^
        --labels ..\\frame_labels_v4.csv --eval-from 1118 --save-video

Sorties (dossier results\\<nom de la vidéo>) :  frames.csv, events.csv, summary.json, annotated.mp4

Sans --labels, il fonctionne comme un moniteur (pas de chiffres de précision). Avec --labels, il calcule les fausses
alertes, la détection, les délais ET les temps de calcul de chaque pilier sur TA machine.
"""
import argparse
import csv
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtconv_sd  # noqa: E402,F401  (nécessaire pour recharger les modèles entraînés avec la perte SD)
import vae_gpc as V  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ANOMALOUS = {"dechirure", "matiere_off", "corps_etranger"}     # classes qui déclenchent une alerte
LABEL_FIX = {"matiere_en_trop": "matiere_on", "petit_deversement": "matiere_off"}   # noms des anciens fichiers d'étiquettes
LEVELS = ["NORMAL", "POTENTIAL_ANOMALY", "KNOWN_DEFECT", "JAM_CRITICAL"]
COLORS = {"NORMAL": (90, 214, 95), "POTENTIAL_ANOMALY": (255, 160, 70), "KNOWN_DEFECT": (0, 176, 255), "JAM_CRITICAL": (60, 60, 255)}


# ───────────────────────── Pilier 1 : flux optique ─────────────────────────
class FlowPillar:
    """Mouvement moyen M_t sur la bande. Arrêt = M_t sous theta_rel x (mouvement normal) pendant n_consec images.
    Si la bande n'a pas assez de texture pour mesurer un mouvement (comme sur demo.mp4), le pilier se désactive
    et le DIT, au lieu de déclarer de faux arrêts."""

    def __init__(self, theta_rel=0.35, n_consec=3, calib=60, min_motion=0.05, width=320):
        self.theta_rel, self.n_consec, self.calib, self.min_motion, self.width = theta_rel, n_consec, calib, min_motion, width
        self.prev, self.hist, self.baseline, self.low = None, [], None, 0
        self.usable = None

    def update(self, frame, gap=1):
        w0 = frame.shape[1]
        crop = frame[:, int(w0 * V.BELT_X0_FRAC):]
        h = int(crop.shape[0] * self.width / crop.shape[1])
        g = cv2.cvtColor(cv2.resize(crop, (self.width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mt = 0.0
        if self.prev is not None:
            fl = cv2.calcOpticalFlowFarneback(self.prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mt = float(np.mean(np.hypot(fl[..., 0], fl[..., 1]))) / max(1, gap)     # pixels par image vidéo
            if self.baseline is None:
                self.hist.append(mt)
                if len(self.hist) >= self.calib:
                    self.baseline = float(np.median(self.hist))
                    self.usable = self.baseline >= self.min_motion
            elif self.usable:
                self.low = self.low + 1 if mt < self.theta_rel * self.baseline else 0
        self.prev = g
        return {"mt": mt, "jam": bool(self.usable and self.low >= self.n_consec), "usable": self.usable}


# ───────────────────────── Pilier 2 : YOLO ─────────────────────────
class YoloPillar:
    def __init__(self, weights, imgsz=480, conf=0.15, every=3, tau=0.5, tau_by_class=None, weak_tau=0.15):
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.every, self.tau = imgsz, conf, every, tau
        # une déchirure est fine et peu contrastée : on l'accepte à une confiance plus basse que les autres classes
        self.tau_by_class = {"dechirure": 0.30} if tau_by_class is None else tau_by_class
        self.weak_tau = weak_tau          # détection « faible » : ne déclenche une alerte QUE si le VAE la confirme
        self.dets, self.age = [], 10 ** 9

    def update(self, frame, idx):
        ran = idx % self.every == 0
        if ran:
            r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device="cpu", verbose=False)[0]
            self.dets = []
            for b in r.boxes:
                self.dets.append((self.model.names[int(b.cls[0])], float(b.conf[0]), [int(v) for v in b.xyxy[0].tolist()]))
            self.age = 0
        else:
            self.age += 1
        hold = self.age < 2 * self.every                    # une détection reste valable un court instant
        alert = hold and any(c in ANOMALOUS and p >= self.tau_by_class.get(c, self.tau) for c, p, _ in self.dets)
        weak = hold and not alert and any(c in ANOMALOUS and p >= self.weak_tau for c, p, _ in self.dets)
        return {"ran": ran, "dets": self.dets if hold else [], "alert": alert, "weak": weak, "tau_by_class": self.tau_by_class, "tau": self.tau}


# ───────────────────────── Pilier 3 : VAE ─────────────────────────
class VaePillar:
    def __init__(self, path, thr=0.0, every=1):
        self.sc = V.VaeScorerV2(path, device="cpu")
        if thr:
            self.sc.alarm.thr = thr
        self.every, self.last = every, (False, 0.0, 0.0)

    @property
    def thr(self):
        return self.sc.alarm.thr

    def update(self, frame, idx):
        if idx % self.every == 0:
            self.last = self.sc.step(frame)
        flag, raw, smooth = self.last
        return {"alarm": bool(flag), "score": raw, "smooth": smooth}


# ───────────────────────── Pilier 4 : BLIP (facultatif, en arrière-plan) ─────────────────────────
class VlmPillar:
    """Description d'un événement par BLIP. UN seul travailleur, UNE seule demande en attente : si BLIP est occupé,
    on ignore la demande (il ne ralentit jamais la boucle principale). Il DECRIT, il ne vérifie pas.
    Essaie d'abord BLIP-VQA (question sur l'image), puis BLIP-légende si la classe VQA n'est pas disponible."""

    def __init__(self, model_id="Salesforce/blip-vqa-base", caption_id="Salesforce/blip-image-captioning-base"):
        self.mode = "vqa"
        try:
            try:
                from transformers import BlipForQuestionAnswering, BlipProcessor
            except ImportError:                                   # import direct, sans passer par l'index paresseux de transformers
                from transformers.models.blip.modeling_blip import BlipForQuestionAnswering
                from transformers.models.blip.processing_blip import BlipProcessor
            self.proc = BlipProcessor.from_pretrained(model_id)
            self.model = BlipForQuestionAnswering.from_pretrained(model_id).eval()
        except Exception as e_vqa:
            try:
                from transformers import BlipForConditionalGeneration, BlipProcessor
                self.mode = "caption"
                self.proc = BlipProcessor.from_pretrained(caption_id)
                self.model = BlipForConditionalGeneration.from_pretrained(caption_id).eval()
            except Exception as e_cap:
                raise RuntimeError(f"BLIP indisponible (VQA : {type(e_vqa).__name__}: {str(e_vqa)[:90]} | légende : {type(e_cap).__name__}: {str(e_cap)[:90]})")
        self.q, self.out = queue.Queue(maxsize=1), []
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, frame, idx, context):
        try:
            self.q.put_nowait((frame.copy(), idx, context))
        except queue.Full:
            pass

    def _work(self):
        from PIL import Image
        while True:
            frame, idx, ctx = self.q.get()
            try:
                t = time.perf_counter()
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if self.mode == "vqa":
                    # BLIP-VQA répond souvent « none » à une question sur une « anomalie » : on pose d'abord une question
                    # descriptive, puis une seconde si la réponse est vide. Une réponse vide est affichée comme telle.
                    questions = ["What objects are on the conveyor belt?", "What is lying on the belt?",
                                 "Is the conveyor belt damaged or torn?"]
                    text = ""
                    for qn in questions:
                        inp = self.proc(img, qn, return_tensors="pt")
                        with torch.no_grad():
                            ids = self.model.generate(**inp, max_new_tokens=20)
                        a = self.proc.decode(ids[0], skip_special_tokens=True).strip()
                        if a.lower() not in ("", "none", "nothing", "no", "nobody", "n/a"):
                            text = a if qn != questions[2] else f"belt damage: {a}"
                            break
                    if not text:
                        text = "(no precise object recognised)"
                else:
                    inp = self.proc(images=img, text="a conveyor belt with", return_tensors="pt")
                    with torch.no_grad():
                        ids = self.model.generate(**inp, max_new_tokens=20)
                    text = self.proc.decode(ids[0], skip_special_tokens=True)
                self.out.append({"frame": idx, "context": ctx, "text": text,
                                 "seconds": round(time.perf_counter() - t, 2), "mode": self.mode})
            except Exception as e:                                # une erreur de BLIP ne doit jamais arrêter le système
                self.out.append({"frame": idx, "context": ctx, "text": f"(BLIP a échoué : {type(e).__name__})", "seconds": 0, "mode": self.mode})


# ───────────────────────── Fusion ─────────────────────────
def fuse(flow, yolo, vae):
    if flow["jam"]:
        return "JAM_CRITICAL"
    if yolo["alert"] or (vae["alarm"] and yolo.get("weak")):     # une détection YOLO faible + un écart du VAE = défaut connu
        return "KNOWN_DEFECT"
    if vae["alarm"]:
        return "POTENTIAL_ANOMALY"
    return "NORMAL"


def reasons(flow, yolo, vae, thr):
    """Toutes les raisons actives en même temps (la fusion n'affiche que le niveau le plus grave ; l'opérateur doit tout voir)."""
    r, seen = [], set()
    if flow["jam"]:
        r.append("Arrêt de la bande")
    for c, p, _ in yolo["dets"]:
        if c in seen:
            continue
        if c in ANOMALOUS and p >= yolo.get("tau_by_class", {}).get(c, yolo.get("tau", 0.5)):
            r.append(f"YOLO : {c} ({p:.2f})"); seen.add(c)
        elif c in ANOMALOUS and vae["alarm"]:
            r.append(f"YOLO : {c} ({p:.2f}), faible mais confirmé par le VAE"); seen.add(c)
        elif c == "matiere_on":
            r.append(f"Matière sur la bande ({p:.2f})"); seen.add(c)
    if vae["alarm"]:
        r.append(f"Écart VAE ×{vae['smooth'] / thr:.1f} du seuil")
    return r


def draw(frame, level, flow, yolo, vae, thr, idx):
    out = frame
    for c, pc, (x1, y1, x2, y2) in yolo["dets"]:
        if c in ANOMALOUS and (pc >= 0.25 or vae["alarm"]):                 # les détections très faibles ne s'affichent que si le VAE les confirme
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 176, 255), 2)
            cv2.putText(out, f"{c} {pc:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 176, 255), 2)
    col = COLORS[level]
    cv2.rectangle(out, (0, 0), (out.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(out, f"{level}   image {idx}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    bar = int(min(vae["smooth"] / (thr * 2), 1.0) * 300)
    cv2.rectangle(out, (16, 40), (16 + bar, 54), col, -1)
    cv2.rectangle(out, (16, 40), (316, 54), (160, 160, 160), 1)
    cv2.line(out, (166, 36), (166, 58), (255, 255, 255), 2)
    mt = f"flux M_t={flow['mt']:.2f}" if flow["usable"] else "flux : non mesurable (bande trop uniforme)"
    cv2.putText(out, f"VAE {vae['smooth']:.4f} (seuil {thr:.4f})    {mt}", (330, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1)
    return out


# ───────────────────────── Évaluation ─────────────────────────
def evaluate(rows, labels_path, eval_from, fps):
    lab = list(csv.DictReader(open(labels_path, encoding="utf-8")))
    n = min(len(lab), len(rows))
    y = np.array([1 if lab[i]["label"] == "bad" else 0 for i in range(n)])
    alert = np.array([r["level"] != "NORMAL" for r in rows[:n]])
    y_alert = np.array([r["yolo_alert"] for r in rows[:n]])
    v_alert = np.array([r["vae_alarm"] for r in rows[:n]])
    stall = np.array([int(lab[i].get("stall", 0) or 0) for i in range(n)])
    has_stall = "stall" in lab[0]
    jam = np.array([r["level"] == "JAM_CRITICAL" for r in rows[:n]])
    idx = np.arange(eval_from, n)
    tail = np.zeros(n, bool)
    for i in range(1, n):
        if y[i] == 0 and y[i - 1] == 1:
            tail[i:i + 12] = True
    g = idx[(y[idx] == 0) & (stall[idx] == 0)]          # images saines ET bande en marche
    g2 = g[~tail[g]]
    b = idx[y[idx] == 1]
    res = {"images_evaluees": f"{eval_from}-{n - 1}", "saines": int(len(g)), "anormales": int(len(b)),
           "fausses_alertes_brutes": float(alert[g].mean()), "fausses_alertes_hors_queue": float(alert[g2].mean()),
           "detection_systeme": float(alert[b].mean()), "detection_YOLO_seul": float(y_alert[b].mean()),
           "detection_VAE_seul": float(v_alert[b].mean()), "fausses_alertes_YOLO_hors_queue": float(y_alert[g2].mean()),
           "fausses_alertes_VAE_hors_queue": float(v_alert[g2].mean()), "periodes": [], "par_classe": {}}
    i = eval_from
    while i < n:
        if y[i] == 1 and (i == 0 or y[i - 1] == 0):
            j = i
            while j < n and y[j] == 1:
                j += 1
            first = next((m for m in range(i, j) if alert[m]), None)
            res["periodes"].append({"images": f"{i}-{j - 1}", "delai_images": None if first is None else first - i,
                                    "delai_s": None if first is None else round((first - i) / fps, 2)})
            i = j
        else:
            i += 1
    if has_stall:
        st = idx[stall[idx] == 1]
        res["arret_bande"] = {"images_a_l_arret": int(len(st)), "detectees_JAM": float(jam[st].mean()) if len(st) else None,
                              "fausses_JAM_bande_en_marche": float(jam[stall == 0][eval_from:].mean()) if n > eval_from else None, "periodes": []}
        i = eval_from
        while i < n:
            if stall[i] == 1 and (i == 0 or stall[i - 1] == 0):
                j = i
                while j < n and stall[j] == 1:
                    j += 1
                first = next((m for m in range(i, j) if jam[m]), None)
                res["arret_bande"]["periodes"].append({"images": f"{i}-{j - 1}", "delai_images": None if first is None else first - i,
                                                       "delai_s": None if first is None else round((first - i) / fps, 2)})
                i = j
            else:
                i += 1
    # détection de chaque type par YOLO (parmi les images où ce type est présent)
    for cls in ["dechirure", "matiere_off", "matiere_on", "corps_etranger"]:
        have = [m for m in b if cls in [LABEL_FIX.get(c, c) for c in lab[m]["classes"].split("|") if c]]
        if have:
            hit = sum(1 for m in have if cls in rows[m]["yolo_classes"].split("|"))
            res["par_classe"][cls] = {"images": len(have), "vue_par_YOLO": round(hit / len(have), 3)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--eval-from", type=int, default=1118, help="première image évaluée (fond jamais vu à l'entraînement)")
    ap.add_argument("--yolo", default="models/sd.pt")
    ap.add_argument("--vae", default="models/vae_gpc.pt")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--yolo-every", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.5, help="confiance YOLO minimale pour une alerte")
    ap.add_argument("--vae-thr", type=float, default=0.0, help="seuil VAE (0 = celui enregistré dans le modèle)")
    ap.add_argument("--vlm", action="store_true", help="active BLIP en arrière-plan (lent sur processeur)")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.set_num_threads(4)
    name = os.path.splitext(os.path.basename(a.video))[0]
    out = a.out or os.path.join("results", name)
    os.makedirs(out, exist_ok=True)

    flow, yolo = FlowPillar(), YoloPillar(a.yolo, a.imgsz, every=a.yolo_every, tau=a.tau)
    vae = VaePillar(a.vae, a.vae_thr)
    vlm = VlmPillar() if a.vlm else None
    print(f"YOLO {a.yolo} ({a.imgsz} px, 1 image sur {a.yolo_every}) | VAE {a.vae} seuil {vae.thr:.5f} | BLIP {'oui' if vlm else 'non'}")

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    wr = None
    rows, events, tm = [], [], {"flow": [], "yolo": [], "vae": [], "total": []}
    prev_level, idx = "NORMAL", 0
    while True:
        ok, frame = cap.read()
        if not ok or (a.max_frames and idx >= a.max_frames):
            break
        t0 = time.perf_counter()
        f = flow.update(frame)
        t1 = time.perf_counter()
        y = yolo.update(frame, idx)
        t2 = time.perf_counter()
        v = vae.update(frame, idx)
        t3 = time.perf_counter()
        level = fuse(f, y, v)
        tm["flow"].append(t1 - t0)
        tm["vae"].append(t3 - t2)
        if y["ran"]:
            tm["yolo"].append(t2 - t1)
        tm["total"].append(t3 - t0)
        if level != prev_level:
            events.append({"frame": idx, "t_s": round(idx / fps, 2), "de": prev_level, "vers": level})
            if vlm and level != "NORMAL":
                vlm.submit(frame, idx, {"niveau": level, "yolo": [(c, round(p, 2)) for c, p, _ in y["dets"]], "vae": round(v["smooth"], 5)})
            prev_level = level
        rows.append({"frame": idx, "level": level, "mt": round(f["mt"], 4), "jam": int(f["jam"]), "yolo_alert": int(y["alert"]),
                     "yolo_weak": int(bool(y.get("weak"))), "yolo_classes": "|".join(sorted({c for c, _, _ in y["dets"]})), "vae_score": round(v["score"], 6),
                     "vae_smooth": round(v["smooth"], 6), "vae_alarm": int(v["alarm"])})
        if a.save_video:
            if wr is None:
                wr = cv2.VideoWriter(os.path.join(out, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
            wr.write(draw(frame.copy(), level, f, y, v, vae.thr, idx))
        idx += 1
        if idx % 100 == 0:
            print(f"  images traitées : {idx}  ({1000 * np.mean(tm['total'][-100:]):.0f} ms/image)", flush=True)
    cap.release()
    if wr:
        wr.release()

    ms = {k: round(1000 * float(np.mean(v)), 1) for k, v in tm.items() if v}
    summary = {"video": a.video, "images": idx, "fps_video": fps, "temps_moyen_ms": ms,
               "images_par_seconde_traitees": round(1000 / ms["total"], 1),
               "flux_optique_utilisable": flow.usable, "reglages": {"yolo": a.yolo, "imgsz": a.imgsz, "yolo_every": a.yolo_every,
                                                                 "tau": a.tau, "vae_thr": vae.thr, "vae_k": vae.sc.meta["k"]}}
    if a.labels:
        summary["evaluation"] = evaluate(rows, a.labels, a.eval_from, fps)
    if vlm:
        time.sleep(1)
        summary["blip"] = vlm.out
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2, ensure_ascii=False)
    with open(os.path.join(out, "frames.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "events.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "t_s", "de", "vers"])
        w.writeheader()
        w.writerows(events)

    print("\n===== RESUME =====")
    print(f"images : {idx} | temps moyen par image : {ms}")
    print(f"vitesse de traitement : {summary['images_par_seconde_traitees']} images/s sur cette machine")
    print("flux optique :", "utilisable" if flow.usable else "DESACTIVE (bande trop uniforme pour mesurer un mouvement)")
    if "evaluation" in summary:
        e = summary["evaluation"]
        print(f"\nEvaluation images {e['images_evaluees']} ({e['saines']} saines, {e['anormales']} anormales)")
        print(f"  fausses alertes (hors queue) : système {e['fausses_alertes_hors_queue']:.1%} | YOLO {e['fausses_alertes_YOLO_hors_queue']:.1%} | VAE {e['fausses_alertes_VAE_hors_queue']:.1%}")
        print(f"  détection par image          : système {e['detection_systeme']:.1%} | YOLO seul {e['detection_YOLO_seul']:.1%} | VAE seul {e['detection_VAE_seul']:.1%}")
        for p in e["periodes"]:
            print(f"  période {p['images']} : délai {p['delai_images']} images ({p['delai_s']} s)")
        if "arret_bande" in e:
            a_ = e["arret_bande"]
            print(f"  ARRET DE BANDE : {a_['images_a_l_arret']} images à l'arrêt | JAM détecté sur {a_['detectees_JAM']:.1%} | faux JAM bande en marche : {a_['fausses_JAM_bande_en_marche']:.1%}")
            for p in a_["periodes"]:
                print(f"    arrêt {p['images']} : JAM_CRITICAL après {p['delai_images']} images ({p['delai_s']} s)")
        for c, d in e["par_classe"].items():
            print(f"  {c:16s}: {d['images']} images | vu par YOLO {d['vue_par_YOLO']:.0%}")
    print("\nrésultats dans :", out)


if __name__ == "__main__":
    main()