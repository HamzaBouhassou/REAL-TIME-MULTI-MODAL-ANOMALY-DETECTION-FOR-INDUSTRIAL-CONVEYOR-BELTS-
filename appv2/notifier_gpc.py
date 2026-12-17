"""
notifier_gpc.py : alertes par e-mail, SMS et Telegram pour le système GPC v2.

  - Les identifiants sont lus dans  config_gpc.json  (jamais dans le code). NE LES COLLE JAMAIS dans une conversation.
  - Chaque envoi se fait dans un fil séparé : une panne réseau ne ralentit jamais la détection.
  - Délai minimal entre deux alertes d'un même canal, et plafond d'SMS par heure (les SMS coûtent de l'argent).
  - Mode simulation (dry_run) : si un canal n'est pas configuré, l'alerte est seulement écrite dans le journal
    (visible dans le tableau de bord). Pratique pour une démonstration sans identifiants.

Utilisation (dans le serveur) :
    n = Notifier("config_gpc.json")
    n.alert("KNOWN_DEFECT", snapshot_jpg_bytes, {"classes": "dechirure 0.82", "vae": 0.0061})
    n.describe("Une barre métallique est posée sur la bande.", {"niveau": "KNOWN_DEFECT"})   # texte BLIP, plus tard
    n.log   # liste des envois, pour l'interface
"""
import json
import os
import smtplib
import threading
import time
from email.message import EmailMessage

import requests

DEFAULT = {
    "email": {"enabled": False, "smtp_host": "smtp.gmail.com", "smtp_port": 587, "user": "", "password": "", "to": []},
    "telegram": {"enabled": False, "bot_token": "", "chat_ids": [], "api_base": "https://api.telegram.org"},
    "sms": {"enabled": False, "provider": "clicksend", "username": "", "api_key": "", "to": [], "sender": "GPC",
            "api_url": "https://rest.clicksend.com/v3/sms/send",
            "account_sid": "", "auth_token": "", "from_number": "", "twilio_base": "https://api.twilio.com"},
    "push": {"enabled": False, "expo_tokens": [], "api_url": "https://exp.host/--/api/v2/push/send"},
    "powerbi": {"enabled": False, "push_url": ""},
    "rules": {"cooldown_s": 60, "push_levels": ["JAM_CRITICAL", "KNOWN_DEFECT", "POTENTIAL_ANOMALY"], "sms_levels": ["JAM_CRITICAL", "KNOWN_DEFECT"], "sms_max_per_hour": 6,
              "email_levels": ["JAM_CRITICAL", "KNOWN_DEFECT", "POTENTIAL_ANOMALY"],
              "telegram_levels": ["JAM_CRITICAL", "KNOWN_DEFECT", "POTENTIAL_ANOMALY"]},
}
TITLES = {"JAM_CRITICAL": "ARRET CRITIQUE de la bande", "KNOWN_DEFECT": "Defaut connu detecte",
          "POTENTIAL_ANOMALY": "Anomalie potentielle", "NORMAL": "Retour a la normale"}


def _merge(base, over):
    out = json.loads(json.dumps(base))
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


class Notifier:
    def __init__(self, path="config_gpc.json"):
        self.path = path
        self.cfg = DEFAULT
        self.load()
        self.log, self.last_sent, self.sms_times = [], {}, []
        self.lock = threading.Lock()

    def load(self):
        user = {}
        if os.path.exists(self.path):
            user = json.load(open(self.path, encoding="utf-8-sig"))
        self.cfg = _merge(DEFAULT, user)
        # variables d'environnement possibles (plus sûr que d'écrire un mot de passe dans un fichier)
        env = os.environ
        if env.get("GPC_TELEGRAM_TOKEN"):
            self.cfg["telegram"].update(enabled=True, bot_token=env["GPC_TELEGRAM_TOKEN"])
        if env.get("GPC_TELEGRAM_CHAT"):
            self.cfg["telegram"]["chat_ids"] = [env["GPC_TELEGRAM_CHAT"]]
        if env.get("GPC_SMTP_PASSWORD"):
            self.cfg["email"]["password"] = env["GPC_SMTP_PASSWORD"]
        if env.get("GPC_SMS_KEY"):
            self.cfg["sms"]["api_key"] = env["GPC_SMS_KEY"]

    def _sms_ready(self):
        s = self.cfg["sms"]
        if not (s["enabled"] and s["to"]):
            return False
        if s.get("provider") == "twilio":
            return bool(s["account_sid"] and s["auth_token"] and s["from_number"])
        return bool(s["api_key"])

    # ---------- état affiché dans l'interface ----------
    def status(self):
        c = self.cfg
        return {"email": bool(c["email"]["enabled"] and c["email"]["user"] and c["email"]["to"]),
                "telegram": bool(c["telegram"]["enabled"] and c["telegram"]["bot_token"] and c["telegram"]["chat_ids"]),
                "sms": self._sms_ready(),
                "push": bool(c["push"]["enabled"] and c["push"]["expo_tokens"])}

    def diagnose(self):
        """Pourquoi un canal est inactif (affiché dans l'interface)."""
        c, out = self.cfg, []
        t, e, s = c["telegram"], c["email"], c["sms"]
        if not t["enabled"] or not (t["bot_token"] and t["chat_ids"]) or "COLLE" in str(t["bot_token"]) + str(t["chat_ids"]):
            out.append("Telegram : " + ("enabled=false" if not t["enabled"] else "token ou identifiant de discussion manquant"))
        if not e["enabled"] or not (e["user"] and e["to"]):
            out.append("E-mail : " + ("enabled=false" if not e["enabled"] else "adresse ou destinataire manquant"))
        elif not e["password"] or "MOT_DE_PASSE" in e["password"]:
            out.append("E-mail : mot de passe d'application manquant")
        if not self._sms_ready():
            out.append("SMS : " + ("enabled=false" if not s["enabled"] else "identifiants ou numéro manquants (" + s.get("provider", "clicksend") + ")"))
        p = c["push"]
        if not p["enabled"] or not p["expo_tokens"]:
            out.append("Push mobile : " + ("enabled=false" if not p["enabled"] else "jeton Expo manquant"))
        if not os.path.exists(self.path):
            out.insert(0, f"fichier {os.path.basename(self.path)} introuvable (copie config_gpc.example.json)")
        return out

    def _record(self, channel, level, ok, detail):
        with self.lock:
            self.log.append({"t": time.strftime("%H:%M:%S"), "ts": time.time(), "channel": channel, "level": level, "ok": ok, "detail": str(detail)[:160]})
            self.log = self.log[-300:]

    # ---------- envois (chacun dans un fil) ----------
    def alert(self, level, snapshot=None, info=None):
        info = info or {}
        text = self._text(level, info)
        for ch, fn, key in (("telegram", self._telegram, "telegram_levels"), ("push", self._push, "push_levels"),
                            ("email", self._email, "email_levels"), ("sms", self._sms, "sms_levels")):
            if level not in self.cfg["rules"][key]:
                continue
            if not self._allowed(ch, level):
                self._record(ch, level, None, "ignoré (délai minimal entre deux alertes)")
                continue
            threading.Thread(target=self._run, args=(ch, fn, level, text, snapshot), daemon=True).start()

    def describe(self, text, info=None):
        """Texte de BLIP, envoyé SEULEMENT sur Telegram (gratuit) une fois prêt."""
        threading.Thread(target=self._run, args=("telegram", self._telegram, "DESCRIPTION", "Description (BLIP) : " + text, None), daemon=True).start()

    def test(self):
        for ch, fn in (("telegram", self._telegram), ("push", self._push), ("email", self._email), ("sms", self._sms)):
            threading.Thread(target=self._run, args=(ch, fn, "TEST", "Test de connexion GPC : si vous lisez ce message, ce canal fonctionne.", None), daemon=True).start()

    # ---------- interne ----------
    def _allowed(self, ch, level):
        now = time.time()
        with self.lock:
            if now - self.last_sent.get((ch, level), 0) < self.cfg["rules"]["cooldown_s"]:
                return False
            if ch == "sms":
                self.sms_times = [t for t in self.sms_times if now - t < 3600]
                if len(self.sms_times) >= self.cfg["rules"]["sms_max_per_hour"]:
                    return False
                self.sms_times.append(now)
            self.last_sent[(ch, level)] = now
        return True

    def _text(self, level, info):
        title = TITLES.get(level, level)
        if level == "POTENTIAL_ANOMALY" and any(str(r).startswith("Matière sur la bande") for r in (info.get("reasons") or [])):
            title = "Matiere detectee sur la bande (a verifier)"      # YOLO a reconnu la matiere : ce n'est pas un objet inconnu
        parts = [f"[GPC] {title}", time.strftime("%Y-%m-%d %H:%M:%S")]
        if info.get("reasons"):
            parts.append("Causes : " + " ; ".join(info["reasons"]))
        if info.get("classes"):
            parts.append("YOLO : " + str(info["classes"]))
        if info.get("vae") is not None:
            parts.append(f"VAE : {info['vae']:.4f}")
        if info.get("source"):
            parts.append("Source : " + str(info["source"]))
        return "\n".join(parts)

    def _run(self, ch, fn, level, text, snapshot):
        if not self.status()[ch]:
            self._record(ch, level, "sim", "NON ENVOYE (canal non configuré, simulation) : " + text.replace("\n", " | "))
            return
        try:
            self._record(ch, level, True, fn(level, text, snapshot) or "envoyé")
        except Exception as e:
            self._record(ch, level, False, f"échec : {e}")

    def _telegram(self, level, text, snapshot):
        c = self.cfg["telegram"]
        for chat in c["chat_ids"]:
            base = f"{c['api_base']}/bot{c['bot_token']}"
            if snapshot:
                r = requests.post(base + "/sendPhoto", data={"chat_id": chat, "caption": text},
                                  files={"photo": ("alerte.jpg", snapshot, "image/jpeg")}, timeout=15)
            else:
                r = requests.post(base + "/sendMessage", data={"chat_id": chat, "text": text}, timeout=15)
            r.raise_for_status()
        return f"envoyé à {len(c['chat_ids'])} destinataire(s)"

    def _push(self, level, text, snapshot):
        """Notification sur l'application mobile (service Expo, le même que l'ancien système)."""
        c = self.cfg["push"]
        title = f"GPC · {TITLES.get(level, level)}"
        body = text.split("\n", 1)[1] if "\n" in text else text
        msgs = [{"to": t, "title": title, "body": body[:400], "sound": "default", "priority": "high",
                 "data": {"level": level, "time": time.strftime("%H:%M:%S")}} for t in c["expo_tokens"]]
        r = requests.post(c["api_url"], json=msgs, headers={"Accept": "application/json"}, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        data = data if isinstance(data, list) else [data]
        bad = [d for d in data if d.get("status") != "ok"]
        if bad:
            raise RuntimeError(bad[0].get("message") or bad[0].get("details") or "refusé par Expo")
        return f"notification envoyée à {len(c['expo_tokens'])} appareil(s)"

    def _email(self, level, text, snapshot):
        c = self.cfg["email"]
        m = EmailMessage()
        m["Subject"] = f"[GPC] {TITLES.get(level, level)}"
        m["From"], m["To"] = c["user"], ", ".join(c["to"])
        m.set_content(text)
        if snapshot:
            m.add_attachment(snapshot, maintype="image", subtype="jpeg", filename="alerte.jpg")
        with smtplib.SMTP(c["smtp_host"], int(c["smtp_port"]), timeout=20) as s:
            s.ehlo()
            if s.has_extn("starttls"):                 # chiffrement dès que le serveur le propose (Gmail, Outlook...)
                s.starttls()
                s.ehlo()
            if c["password"]:
                s.login(c["user"], c["password"])
            s.send_message(m)
        return f"envoyé à {len(c['to'])} destinataire(s)"

    def _sms(self, level, text, snapshot):
        c = self.cfg["sms"]
        if c.get("provider") == "twilio":
            short = f"GPC {TITLES.get(level, level)} {time.strftime('%H:%M:%S')}"[:150]
            url = f"{c['twilio_base']}/2010-04-01/Accounts/{c['account_sid']}/Messages.json"
            for dest in c["to"]:
                r = requests.post(url, data={"To": dest, "From": c["from_number"], "Body": short}, auth=(c["account_sid"], c["auth_token"]), timeout=15)
                if r.status_code not in (200, 201):
                    try:
                        j = r.json()
                        raise RuntimeError(f"Twilio {j.get('code')} : {j.get('message')}")
                    except ValueError:
                        r.raise_for_status()
            return f"SMS Twilio envoyé à {len(c['to'])} numéro(s)"
        short = f"GPC {TITLES.get(level, level)} {time.strftime('%H:%M:%S')}"[:150]      # un SMS = court (et sans accents)
        body = {"messages": [{"source": "gpc", "from": c["sender"], "body": short, "to": t} for t in c["to"]]}
        r = requests.post(c["api_url"], json=body, auth=(c["username"], c["api_key"]), timeout=15)
        r.raise_for_status()
        return f"SMS envoyé à {len(c['to'])} numéro(s)"