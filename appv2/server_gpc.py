"""
server_gpc.py : serveur du tableau de bord GPC v2 (remplace main.py + runner.py pour la démonstration).

Lancement (depuis le dossier appv2, venv activé) :
    python -m uvicorn server_gpc:app --port 8000
puis ouvrir  http://127.0.0.1:8000

  - lit une vidéo de static_files (ou une caméra), la boucle, et applique les 4 piliers + la fusion ;
  - garde en temps réel : la vidéo annotée (MJPEG), l'état (JSON), les événements, les descriptions BLIP, le journal des envois ;
  - envoie les alertes par e-mail / SMS / Telegram (config_gpc.json) ;
  - saute des images pour rester en temps réel sur un processeur lent (le flux optique est corrigé en conséquence).
"""
import glob
import json
import os
import threading
import time

import cv2
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse, PlainTextResponse
from pydantic import BaseModel

import pipeline_gpc as P
from notifier_gpc import Notifier
from powerbi_export import SessionRecorder
from powerbi_push import push as pbi_push, to_rows as pbi_rows

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.abspath(os.path.join(HERE, "..", "static_files"))
EXPORTS = os.path.join(HERE, "exports")
CFG = {"yolo": os.path.join(HERE, "models", "sd.pt"), "vae": os.path.join(HERE, "models", "vae_gpc.pt"),
       "imgsz": 480, "yolo_every": 3, "tau": 0.5, "vae_thr": 0.006, "vlm": False, "realtime": True}


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.running, self.thread, self.gen = False, None, 0
        self.notifier = Notifier(os.path.join(HERE, "config_gpc.json"))
        self.jpeg = None
        self.state = {"running": False, "level": "NORMAL"}
        self.events, self.vae_hist, self.blip_seen = [], [], 0
        self.models, self.ready, self.load_error = None, False, None
        self.vlm, self.vlm_loading, self.vlm_error = None, False, None
        self.last_export, self.export_req, self.last_push = None, False, None

    # ---- chargement des modèles en arrière-plan : la vidéo s'affiche tout de suite, sans attendre ----
    def preload(self):
        def work():
            try:
                torch.set_num_threads(4)
                yolo = P.YoloPillar(CFG["yolo"], CFG["imgsz"], every=CFG["yolo_every"], tau=CFG["tau"])
                vae = P.VaePillar(CFG["vae"], CFG["vae_thr"])
                self.models, self.ready = (yolo, vae), True
            except Exception as e:
                self.load_error = f"{type(e).__name__}: {e}"
        threading.Thread(target=work, daemon=True).start()

    def ensure_vlm(self):
        """BLIP est facultatif : s'il ne se charge pas, le reste du système continue et l'erreur s'affiche dans la carte P4."""
        if self.vlm is not None or self.vlm_loading:
            return
        self.vlm_loading, self.vlm_error = True, None

        def work():
            try:
                self.vlm = P.VlmPillar()
            except Exception as e:
                self.vlm_error = str(e)[:260]
            finally:
                self.vlm_loading = False
        threading.Thread(target=work, daemon=True).start()

    def sources(self):
        return sorted(os.path.basename(p) for p in glob.glob(os.path.join(STATIC, "*.mp4")))

    def start(self, source):
        """Retourne tout de suite : l'ancienne boucle est arrêtée par son numéro, la nouvelle l'attend dans son propre fil."""
        prev = self.thread
        self.running = True
        self.gen += 1
        with self.lock:
            self.state = {"running": True, "starting": True, "level": "NORMAL", "source": source}
        self.thread = threading.Thread(target=self._loop, args=(source, self.gen, prev), daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.gen += 1
        self.jpeg = None
        with self.lock:
            self.state = {"running": False, "level": "NORMAL", "stopped": True}

    # ---- export Power BI : appelé par la boucle (fin de session, fin de vidéo, ou demande manuelle) ----
    def _export(self, rec, vlm, final=True):
        try:
            blips = list(vlm.out) if vlm else []
            blips = [b for b in blips if b["frame"] <= rec.last_idx + 1]
            self.last_export = rec.export(self.notifier.log, blips, final=final)
            cfg_p = self.notifier.cfg.get("powerbi", {})
            if final and cfg_p.get("enabled") and cfg_p.get("push_url") and rec.frames:
                self.last_push = {"session_id": rec.id, "pending": True, "total": len(rec.frames), "at": time.strftime("%H:%M:%S")}
                threading.Thread(target=self._push_powerbi, args=(cfg_p["push_url"], list(rec.frames), rec.started, rec.id), daemon=True).start()
        except Exception as e:
            self.last_export = {"error": f"{type(e).__name__}: {e}", "at": time.strftime("%H:%M:%S")}

    def _push_powerbi(self, url, frames, started, sid):
        """Envoie la session à Power BI dans un fil séparé : une panne réseau ne gêne jamais la détection."""
        try:
            res = pbi_push(url, pbi_rows(frames, started))
            self.last_push = {"session_id": sid, "pending": False, "sent": res["sent"], "total": res["total"],
                              "error": res["errors"][0] if res["errors"] else None, "at": time.strftime("%H:%M:%S")}
        except Exception as e:
            self.last_push = {"session_id": sid, "pending": False, "sent": 0, "error": f"{type(e).__name__}: {e}", "at": time.strftime("%H:%M:%S")}

    # ---- boucle principale ----
    def _loop(self, source, gen, prev=None):
        if prev is not None and prev.is_alive():                 # un seul fil utilise les modèles à la fois
            prev.join(timeout=20)
        path = int(source) if source.isdigit() else os.path.join(STATIC, source)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        # 1) aperçu immédiat de la vidéo pendant que les modèles finissent de se charger
        while self.running and self.gen == gen and not self.ready:
            if self.load_error:
                with self.lock:
                    self.state = {"running": False, "level": "NORMAL", "error": "chargement des modèles : " + self.load_error}
                if self.gen == gen:
                    self.running = False
                cap.release()
                return
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            show = frame.copy()
            cv2.rectangle(show, (0, 0), (show.shape[1], 64), (20, 20, 20), -1)
            cv2.putText(show, "Chargement des modeles...", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 176, 255), 2)
            ok3, buf = cv2.imencode(".jpg", show, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok3:
                self.jpeg = buf.tobytes()
            with self.lock:
                self.state = {"running": True, "loading": True, "level": "NORMAL", "source": os.path.basename(str(path)),
                              "notif": {"status": self.notifier.status(), "log": self.notifier.log[-12:], "hint": self.notifier.diagnose()}}
            time.sleep(1.0 / fps)
        if not (self.running and self.gen == gen):
            cap.release()
            return
        yolo, vae = self.models
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        flow = P.FlowPillar()
        yolo.dets, yolo.age = [], 10 ** 9
        vae.sc.alarm.buf = []
        self.events, self.vae_hist, self.blip_seen = [], [], 0
        prev_level, idx, t0, proc_idx, last_flow_idx = "NORMAL", 0, time.perf_counter(), 0, -1
        pend = None                                              # alerte en attente : on envoie la MEILLEURE image des ~0,8 s qui suivent
        ema = {"flow": 0.0, "yolo": 0.0, "vae": 0.0, "total": 0.0}
        last_proc = t0
        rec = SessionRecorder(EXPORTS, path, fps, {"yolo": CFG["yolo"], "imgsz": CFG["imgsz"], "yolo_every": CFG["yolo_every"],
                                                    "tau": CFG["tau"], "vae_thr": CFG["vae_thr"]})
        while self.running and self.gen == gen:
            vlm = self.vlm if (CFG["vlm"] and self.vlm is not None) else None
            ok, frame = cap.read()
            if not ok:                                          # fin de vidéo : on exporte ce passage, puis on recommence (démo en boucle)
                if rec.frames:
                    self._export(rec, vlm, final=True)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                flow = P.FlowPillar()
                rec = SessionRecorder(EXPORTS, path, fps, {"yolo": CFG["yolo"], "imgsz": CFG["imgsz"], "yolo_every": CFG["yolo_every"],
                                                            "tau": CFG["tau"], "vae_thr": vae.thr})
                prev_level, idx, t0, last_flow_idx, pend = "NORMAL", 0, time.perf_counter(), -1, None
                continue
            ts = time.perf_counter()
            f = flow.update(frame, gap=max(1, idx - last_flow_idx) if last_flow_idx >= 0 else 1)
            last_flow_idx = idx
            t1 = time.perf_counter()
            y = yolo.update(frame, proc_idx)
            t2 = time.perf_counter()
            v = vae.update(frame, proc_idx)
            t3 = time.perf_counter()
            level = P.fuse(f, y, v)
            proc_idx += 1
            for k, d in (("flow", t1 - ts), ("yolo", (t2 - t1) if y["ran"] else None), ("vae", t3 - t2), ("total", t3 - ts)):
                if d is not None:
                    ema[k] = 0.9 * ema[k] + 0.1 * d * 1000 if ema[k] else d * 1000

            why = P.reasons(f, y, v, vae.thr)
            info = {"reasons": why, "classes": ", ".join(f"{c} {p:.2f}" for c, p, _ in y["dets"] if c in P.ANOMALOUS) or None,
                    "vae": v["smooth"], "source": os.path.basename(str(path))}
            rec.frame(idx, level, f, y, v, vae.thr, why, {"flow": (t1 - ts) * 1000, "yolo": (t2 - t1) * 1000 if y["ran"] else None,
                                                          "vae": (t3 - t2) * 1000, "total": (t3 - ts) * 1000})
            if self.export_req:
                self.export_req = False
                self._export(rec, vlm, final=False)
            if level != prev_level:
                rec.event(idx, prev_level, level, why)
                ev = {"t": time.strftime("%H:%M:%S"), "frame": idx, "de": prev_level, "vers": level}
                with self.lock:
                    self.events = (self.events + [ev])[-30:]
                if level != "NORMAL":
                    if vlm:
                        vlm.submit(frame, idx, {"niveau": level})
                    if pend is None:
                        pend = {"n": 0, "score": -1.0, "jpg": None, "level": level, "info": info, "t0": time.perf_counter()}
                prev_level = level
            if pend is not None:
                # la photo envoyée n'est plus celle du premier instant (souvent sans cadre YOLO) mais la plus parlante de la fenêtre
                if level != "NORMAL":
                    rank = {"POTENTIAL_ANOMALY": 1, "KNOWN_DEFECT": 2, "JAM_CRITICAL": 3}[level]
                    conf = max([p for c, p, _ in y["dets"] if c in P.ANOMALOUS] or [0.0])
                    score = rank * 10 + conf + min(v["smooth"] / vae.thr, 3.0) * 0.1
                    if score >= pend["score"]:
                        ok2, buf = cv2.imencode(".jpg", P.draw(frame.copy(), level, f, y, v, vae.thr, idx), [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok2:
                            pend.update(score=score, jpg=buf.tobytes(), level=level, info=info)
                pend["n"] += 1
                if level == "NORMAL" or pend["n"] >= 10 or time.perf_counter() - pend["t0"] >= 0.8:
                    self.notifier.alert(pend["level"], pend["jpg"], pend["info"])
                    pend = None
            if vlm and len(vlm.out) > self.blip_seen:           # une description vient d'arriver
                for item in vlm.out[self.blip_seen:]:
                    self.notifier.describe(item["text"], item["context"])
                self.blip_seen = len(vlm.out)

            self.vae_hist = (self.vae_hist + [round(v["smooth"], 5)])[-200:]
            h, w = frame.shape[:2]
            dets = [{"cls": c, "conf": round(p, 2), "box": [b[0] / w, b[1] / h, b[2] / w, b[3] / h]} for c, p, b in y["dets"]
                    if p >= 0.25 or v["alarm"] or c not in P.ANOMALOUS]
            if self.gen != gen:
                break
            with self.lock:
                self.state = {"running": True, "source": os.path.basename(str(path)), "frame": idx, "level": level, "why": why,
                              "flow": {"mt": round(f["mt"], 3), "usable": f["usable"], "jam": f["jam"],
                                       "baseline": round(flow.baseline, 3) if flow.baseline else None},
                              "yolo": {"dets": dets, "ran": y["ran"], "alert": y["alert"]},
                              "vae": {"score": round(v["score"], 5), "smooth": round(v["smooth"], 5), "thr": round(vae.thr, 5), "alarm": v["alarm"]},
                              "vlm": {"enabled": bool(CFG["vlm"]), "ready": vlm is not None, "loading": self.vlm_loading,
                                      "error": self.vlm_error, "out": (vlm.out[-5:] if vlm else [])},
                              "ms": {k: round(x, 1) for k, x in ema.items()}, "fps_proc": round(1000 / ema["total"], 1) if ema["total"] else 0,
                              "events": self.events[-12:], "vae_hist": self.vae_hist[-120:],
                              "notif": {"status": self.notifier.status(), "log": self.notifier.log[-12:], "hint": self.notifier.diagnose()}}
            ok3, buf = cv2.imencode(".jpg", P.draw(frame.copy(), level, f, y, v, vae.thr, idx), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok3 and self.gen == gen:
                self.jpeg = buf.tobytes()

            # temps réel : si on est en retard sur la vidéo, on saute des images ; si on est en avance, on attend
            idx += 1
            if CFG["realtime"] and isinstance(path, str):
                due = (time.perf_counter() - t0) * fps
                behind = int(due - idx)
                if behind > 0:
                    for _ in range(min(behind, 8)):
                        if not cap.grab():
                            break
                        idx += 1
                elif behind < -1:
                    time.sleep(min(0.2, (-behind) / fps))
        cap.release()
        if rec.frames:                                          # fin de session (Arrêter, nouvelle vidéo, ou arrêt du serveur propre)
            self._export(rec, self.vlm, final=True)


engine = Engine()
app = FastAPI()


@app.on_event("startup")
def _startup():
    engine.preload()                                             # les modèles chargent pendant que tu ouvres la page


class Start(BaseModel):
    source: str


class Settings(BaseModel):
    vae_thr: float | None = None
    tau: float | None = None
    vlm: bool | None = None


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(HERE, "dashboard_3d.html"), encoding="utf-8").read()


@app.get("/vendor/three.min.js")
def three():
    return FileResponse(os.path.join(HERE, "vendor", "three.min.js"), media_type="application/javascript")


@app.get("/api/sources")
def sources():
    return {"videos": engine.sources(), "default": next((s for s in engine.sources() if "motion" in s), (engine.sources() or [""])[0])}


@app.post("/api/start")
def start(s: Start):
    engine.start(s.source)
    return {"ok": True}


@app.post("/api/stop")
def stop():
    engine.stop()
    return {"ok": True}


@app.post("/api/settings")
def settings(s: Settings):
    if s.vlm is not None:
        CFG["vlm"] = s.vlm
        if s.vlm:
            engine.ensure_vlm()                                  # chargé en arrière-plan, sans bloquer la vidéo
    if s.vae_thr and engine.models:
        engine.models[1].sc.alarm.thr = s.vae_thr
        CFG["vae_thr"] = s.vae_thr
    if s.tau and engine.models:
        engine.models[0].tau = s.tau
        CFG["tau"] = s.tau
    return {"ok": True}


@app.post("/api/test_notify")
def test_notify():
    engine.notifier.load()
    engine.notifier.test()
    return {"ok": True, "status": engine.notifier.status()}


@app.get("/report")
def report():
    """Dernier rapport de session (page HTML autonome)."""
    e = engine.last_export or {}
    p = e.get("report")
    if p and os.path.exists(p):
        return HTMLResponse(open(p, encoding="utf-8").read())
    return PlainTextResponse("Aucun rapport pour l'instant : démarre une vidéo, puis clique sur « Arrêter » (ou sur « Exporter Power BI »).", status_code=404)


@app.post("/api/export_now")
def export_now():
    engine.export_req = True                                     # pris en compte par la boucle à la prochaine image
    return {"ok": True}


@app.post("/api/open_exports")
def open_exports():
    os.makedirs(os.path.join(EXPORTS, "powerbi"), exist_ok=True)
    try:
        os.startfile(os.path.join(EXPORTS, "powerbi"))           # ouvre l'Explorateur Windows
        return {"ok": True}
    except Exception:
        return {"ok": False, "path": os.path.join(EXPORTS, "powerbi")}


@app.get("/api/state")
def state():
    with engine.lock:
        st = dict(engine.state)
    st["export"] = engine.last_export
    st["powerbi_push"] = engine.last_push
    st.setdefault("notif", {"status": engine.notifier.status(), "log": engine.notifier.log[-12:], "hint": engine.notifier.diagnose()})
    return JSONResponse(st)


@app.get("/video_feed")
async def video_feed():
    import asyncio

    async def gen():
        last = None
        while True:
            jpg = engine.jpeg
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.04)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")