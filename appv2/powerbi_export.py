"""
powerbi_export.py : enregistre une session de surveillance et l'exporte en tables CSV propres pour Power BI.

Chaque session (de « Démarrer » à « Arrêter », ou un passage complet de la vidéo) produit :
    exports\\sessions\\<session>\\   : les tables de CETTE session (à ouvrir seule si tu veux)
    exports\\powerbi\\              : les mêmes tables, CUMULEES sur toutes les sessions  <- le dossier à brancher dans Power BI

Tables (schéma en étoile, relie-les par session_id) :
    sessions       1 ligne par session (source, durée, réglages, temps de calcul moyens, nombre d'alertes)
    frames         1 ligne par image traitée : niveau de fusion + sortie de CHAQUE pilier + temps de calcul
    detections     1 ligne par détection YOLO (classe, confiance, boîte)
    events         1 ligne par changement de niveau (avec les causes et la durée du niveau)
    notifications  1 ligne par envoi (canal, statut : envoyé / simulé / échec / ignoré)
    blip           1 ligne par description BLIP
    dim_level, dim_class : petites tables de référence (libellés français, couleurs, ordre de gravité)
Encodage UTF-8 avec BOM, séparateur « , », décimales avec un point.
"""
import csv
import os
import threading
import time

LEVELS = {  # niveau : (rang, libellé, couleur)
    "NORMAL": (0, "Normal", "#5FD68A"),
    "POTENTIAL_ANOMALY": (1, "Anomalie potentielle / objet inconnu", "#5B9BFF"),
    "KNOWN_DEFECT": (2, "Défaut connu", "#FFB000"),
    "JAM_CRITICAL": (3, "Arrêt critique de la bande", "#FF5A4D"),
}
LEVELS_EN = {"NORMAL": "Normal", "POTENTIAL_ANOMALY": "Potential anomaly / unknown object", "KNOWN_DEFECT": "Known defect", "JAM_CRITICAL": "Critical belt stop"}
CLASSES_EN = {"dechirure": "Belt tear", "matiere_off": "Material spilled off the belt", "corps_etranger": "Foreign object",
              "matiere_on": "Material carried on the belt", "tapis": "Belt"}
CLASSES = {  # classe : (libellé, anomalie ?)
    "dechirure": ("Déchirure de la bande", 1),
    "matiere_off": ("Matière tombée hors de la bande", 1),
    "corps_etranger": ("Corps étranger", 1),
    "matiere_on": ("Matière transportée", 0),
    "tapis": ("Bande", 0),
}
FILES = {
    "sessions": ["session_id", "started_at", "ended_at", "source", "wall_s", "video_s", "frames", "fps_video", "fps_processing",
                 "ms_flow", "ms_yolo", "ms_vae", "ms_total", "yolo_model", "yolo_imgsz", "yolo_every", "yolo_tau",
                 "vae_thr", "n_events", "n_alert_events", "pct_frames_in_alert", "complete"],
    "frames": ["session_id", "frame", "t_s", "level", "level_rank", "flow_mt", "flow_usable", "jam", "yolo_ran", "yolo_alert",
               "yolo_weak", "yolo_classes", "yolo_max_conf", "vae_score", "vae_smooth", "vae_thr", "vae_ratio", "vae_alarm",
               "reasons", "ms_flow", "ms_yolo", "ms_vae", "ms_total"],
    "detections": ["session_id", "frame", "t_s", "class", "conf", "is_anomaly", "x1", "y1", "x2", "y2", "cx", "cy", "w", "h", "area"],
    "events": ["session_id", "event_id", "frame", "t_s", "from_level", "to_level", "to_rank", "reasons", "duration_s"],
    "notifications": ["session_id", "time", "channel", "level", "status", "detail"],
    "blip": ["session_id", "frame", "t_s", "text", "seconds", "mode"],
}
FLAT_COLS = ["session", "source", "temps_s", "niveau", "gravite", "mouvement_bande", "arret_bande", "classes_yolo", "confiance_yolo",
             "score_vae", "seuil_vae", "ecart_vae_x_seuil", "alarme_vae", "causes", "latence_ms"]
_MASTER_LOCK = threading.Lock()


def _write(path, cols, rows, append):
    new = not (append and os.path.exists(path) and os.path.getsize(path) > 0)
    with open(path, "a" if append else "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def _fr(x):
    return str(x).replace(".", ",") if isinstance(x, float) else x


def _flat_rows(frames, source):
    return [{"session": r["session_id"], "source": source, "temps_s": _fr(r["t_s"]), "niveau": LEVELS[r["level"]][1], "gravite": r["level_rank"],
             "mouvement_bande": _fr(r["flow_mt"]), "arret_bande": r["jam"], "classes_yolo": r["yolo_classes"], "confiance_yolo": _fr(r["yolo_max_conf"]),
             "score_vae": _fr(r["vae_smooth"]), "seuil_vae": _fr(r["vae_thr"]), "ecart_vae_x_seuil": _fr(r["vae_ratio"]), "alarme_vae": r["vae_alarm"],
             "causes": r["reasons"], "latence_ms": _fr(r["ms_total"])} for r in frames]


def _write_flat(path, rows, append):
    new = not (append and os.path.exists(path) and os.path.getsize(path) > 0)
    with open(path, "a" if append else "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FLAT_COLS, delimiter=";", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def _dims(folder):
    _write(os.path.join(folder, "dim_level.csv"), ["level", "rank", "label_fr", "label_en", "color"],
           [{"level": k, "rank": v[0], "label_fr": v[1], "label_en": LEVELS_EN[k], "color": v[2]} for k, v in LEVELS.items()], False)
    _write(os.path.join(folder, "dim_class.csv"), ["class", "label_fr", "label_en", "is_anomaly"],
           [{"class": k, "label_fr": v[0], "label_en": CLASSES_EN[k], "is_anomaly": v[1]} for k, v in CLASSES.items()], False)


class SessionRecorder:
    def __init__(self, root, source, fps, settings):
        self.root, self.source, self.fps, self.settings = root, os.path.basename(str(source)), float(fps or 25.0), dict(settings)
        self.id = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.t0, self.started = time.time(), time.strftime("%Y-%m-%d %H:%M:%S")
        self.frames, self.dets, self.events, self.last_idx = [], [], [], 0
        self.lock = threading.Lock()
        self.pre_blip = 0

    # ---------- enregistrement (appelé par la boucle de détection) ----------
    def frame(self, idx, level, flow, yolo, vae, thr, why, ms):
        classes = sorted({c for c, _, _ in yolo["dets"]})
        mx = max([p for _, p, _ in yolo["dets"]], default=0.0)
        row = {"session_id": self.id, "frame": idx, "t_s": round(idx / self.fps, 3), "level": level, "level_rank": LEVELS[level][0],
               "flow_mt": round(flow["mt"], 4), "flow_usable": int(bool(flow["usable"])), "jam": int(flow["jam"]),
               "yolo_ran": int(yolo["ran"]), "yolo_alert": int(yolo["alert"]), "yolo_weak": int(bool(yolo.get("weak"))),
               "yolo_classes": "|".join(classes), "yolo_max_conf": round(mx, 3), "vae_score": round(vae["score"], 6),
               "vae_smooth": round(vae["smooth"], 6), "vae_thr": round(thr, 6), "vae_ratio": round(vae["smooth"] / thr, 3) if thr else 0,
               "vae_alarm": int(vae["alarm"]), "reasons": " ; ".join(why), "ms_flow": round(ms.get("flow", 0), 1),
               "ms_yolo": round(ms["yolo"], 1) if ms.get("yolo") is not None else "", "ms_vae": round(ms.get("vae", 0), 1),
               "ms_total": round(ms.get("total", 0), 1)}
        with self.lock:
            self.frames.append(row)
            self.last_idx = idx
            if yolo["ran"]:
                for c, p, (x1, y1, x2, y2) in yolo["dets"]:
                    self.dets.append({"session_id": self.id, "frame": idx, "t_s": round(idx / self.fps, 3), "class": c, "conf": round(p, 3),
                                      "is_anomaly": CLASSES.get(c, ("", 0))[1], "x1": round(x1, 4), "y1": round(y1, 4), "x2": round(x2, 4),
                                      "y2": round(y2, 4), "cx": round((x1 + x2) / 2, 4), "cy": round((y1 + y2) / 2, 4),
                                      "w": round(x2 - x1, 4), "h": round(y2 - y1, 4), "area": round((x2 - x1) * (y2 - y1), 5)})

    def event(self, idx, frm, to, why):
        with self.lock:
            self.events.append({"session_id": self.id, "event_id": len(self.events) + 1, "frame": idx, "t_s": round(idx / self.fps, 3),
                                "from_level": frm, "to_level": to, "to_rank": LEVELS[to][0], "reasons": " ; ".join(why)})

    # ---------- écriture ----------
    def write(self, folder, notif_log, blip_out, final):
        with self.lock:
            frames, dets, events = list(self.frames), list(self.dets), [dict(e) for e in self.events]
        end_t = (self.last_idx + 1) / self.fps
        for i, e in enumerate(events):
            e["duration_s"] = round((events[i + 1]["t_s"] if i + 1 < len(events) else end_t) - e["t_s"], 3)
        n = max(1, len(frames))
        avg = lambda k: round(sum(float(r[k]) for r in frames if r[k] != "") / max(1, sum(1 for r in frames if r[k] != "")), 1)
        alert_frames = sum(1 for r in frames if r["level"] != "NORMAL")
        wall = time.time() - self.t0
        sess = {"session_id": self.id, "started_at": self.started, "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": self.source,
                "wall_s": round(wall, 1), "video_s": round(end_t, 1), "frames": len(frames), "fps_video": self.fps,
                "fps_processing": round(len(frames) / wall, 2) if wall > 0 else 0,
                "ms_flow": avg("ms_flow") if frames else 0, "ms_yolo": avg("ms_yolo") if frames else 0, "ms_vae": avg("ms_vae") if frames else 0,
                "ms_total": avg("ms_total") if frames else 0, "yolo_model": os.path.basename(str(self.settings.get("yolo", ""))),
                "yolo_imgsz": self.settings.get("imgsz"), "yolo_every": self.settings.get("yolo_every"), "yolo_tau": self.settings.get("tau"),
                "vae_thr": self.settings.get("vae_thr"), "n_events": len(events), "n_alert_events": sum(1 for e in events if e["to_level"] != "NORMAL"),
                "pct_frames_in_alert": round(100.0 * alert_frames / n, 2), "complete": int(final)}
        notifs = [{"session_id": self.id, "time": l["t"], "channel": l["channel"], "level": l["level"],
                   "status": {"sim": "simulé", None: "ignoré", True: "envoyé", False: "échec"}.get(l["ok"], str(l["ok"])), "detail": l["detail"]}
                  for l in notif_log if l.get("ts", 0) >= self.t0]
        blips = [{"session_id": self.id, "frame": b["frame"], "t_s": round(b["frame"] / self.fps, 3), "text": b["text"],
                  "seconds": b.get("seconds"), "mode": b.get("mode", "")} for b in blip_out]
        tables = {"sessions": [sess], "frames": frames, "detections": dets, "events": events, "notifications": notifs, "blip": blips}
        return tables

    def export(self, notif_log, blip_out, final=True):
        """Ecrit le dossier de la session ; si final, ajoute aussi aux tables cumulées (dossier powerbi)."""
        sess_dir = os.path.join(self.root, "sessions", self.id)
        os.makedirs(sess_dir, exist_ok=True)
        tables = self.write(sess_dir, notif_log, blip_out, final)
        for name, rows in tables.items():
            _write(os.path.join(sess_dir, name + ".csv"), FILES[name], rows, False)
        _dims(sess_dir)
        flat = _flat_rows(tables["frames"], self.source)
        _write_flat(os.path.join(sess_dir, "rapport_simple.csv"), flat, False)
        try:
            with open(os.path.join(sess_dir, "rapport.html"), "w", encoding="utf-8") as f:
                f.write(build_report(tables))
        except Exception as e:                                   # le rapport ne doit jamais empêcher l'export des tables
            open(os.path.join(sess_dir, "rapport_erreur.txt"), "w", encoding="utf-8").write(str(e))
        if final:
            pb = os.path.join(self.root, "powerbi")
            os.makedirs(pb, exist_ok=True)
            with _MASTER_LOCK:
                for name, rows in tables.items():
                    _write(os.path.join(pb, name + ".csv"), FILES[name], rows, True)
                _dims(pb)
                _write_flat(os.path.join(pb, "rapport_simple.csv"), flat, True)
        return {"session_id": self.id, "folder": sess_dir, "powerbi_folder": os.path.join(self.root, "powerbi"),
                "frames": len(tables["frames"]), "detections": len(tables["detections"]), "events": len(tables["events"]),
                "notifications": len(tables["notifications"]), "report": os.path.join(sess_dir, "rapport.html"), "final": final, "at": time.strftime("%H:%M:%S")}


def build_report(t):
    """Page HTML autonome et bilingue (FR / EN, bouton en haut à droite) qui résume la session."""
    import json
    fr, ev, de, no, se = t["frames"], t["events"], t["detections"], t["notifications"], t["sessions"][0]
    step = max(1, len(fr) // 1200)
    pts = fr[::step]
    by_class, by_notif = {}, {}
    for d in de:
        by_class[d["class"]] = by_class.get(d["class"], 0) + 1
    for n in no:
        k = n["channel"] + "|" + n["status"]
        by_notif[k] = by_notif.get(k, 0) + 1
    data = {"s": {k: se[k] for k in ("session_id", "source", "video_s", "frames", "fps_processing", "ms_total", "ms_flow", "ms_yolo", "ms_vae",
                                      "n_alert_events", "pct_frames_in_alert", "vae_thr", "yolo_model", "yolo_imgsz", "complete")},
            "t": [p["t_s"] for p in pts], "vae": [p["vae_smooth"] for p in pts], "thr": se["vae_thr"], "mt": [p["flow_mt"] for p in pts],
            "lv": [p["level_rank"] for p in pts], "classes": by_class, "notif": by_notif,
            "ev": [{"t": e["t_s"], "lv": e["to_level"], "why": e["reasons"], "d": e["duration_s"]} for e in ev if e["to_level"] != "NORMAL"][:60],
            "labels": {"fr": {k: v[1] for k, v in LEVELS.items()}, "en": LEVELS_EN}, "keys": list(LEVELS.keys()), "colors": [v[2] for v in LEVELS.values()],
            "cls": {"fr": {k: v[0] for k, v in CLASSES.items()}, "en": CLASSES_EN}}
    return _load_template().replace("__DATA__", json.dumps(data, ensure_ascii=False))


_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_template.html")


def _load_template():
    """Le gabarit de la page HTML est dans son propre fichier (report_template.html, à côté de ce fichier)."""
    with open(_TEMPLATE, encoding="utf-8") as f:
        return f.read()