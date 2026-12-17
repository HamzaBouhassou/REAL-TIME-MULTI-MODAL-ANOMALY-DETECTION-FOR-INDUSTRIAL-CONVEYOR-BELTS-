"""
fill_config_from_old.py : recopie TOI-MEME, sur ton ordinateur, les réglages Telegram, Gmail et Push mobile de ton
ancien système (app\\notify.py, app\\push.py, app\\test_email.py) dans config_gpc.json. Les valeurs ne sont JAMAIS
affichées (seulement masquées).

Depuis le dossier appv2, venv activé :
    python fill_config_from_old.py

  - si config_gpc.json est absent, VIDE ou cassé, il en recrée un propre (l'ancien est gardé en config_gpc.broken.txt)
  - garde toujours une copie de sécurité : config_gpc.json.bak
  - écrit le fichier d'un coup (jamais à moitié) ; ne touche à rien d'autre
"""
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notifier_gpc import DEFAULT, _merge  # noqa: E402

OLD = os.path.join("..", "app")
CFG = "config_gpc.json"


def grab(files, names):
    for f in files:
        p = os.path.join(OLD, f)
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8", errors="ignore").read()
        for n in names:
            m = re.search(r"^\s*" + re.escape(n) + r"\s*=\s*[\"']([^\"']+)[\"']", text, re.M)
            if m:
                return m.group(1).strip(), f"{f} ({n})"
    return None, None


def find_expo():
    out = []
    for fn in ("push.py", "notify.py", "config.py", "database.py"):
        p = os.path.join(OLD, fn)
        if os.path.exists(p):
            out += re.findall(r"(?:Exponent|Expo)PushToken\[[^\]]+\]", open(p, encoding="utf-8", errors="ignore").read())
    return sorted(set(out))


def mask(v):
    return "(vide)" if not v else (v[0] + "***@" + v.split("@")[-1] if "@" in v else f"{v[0]}… ({len(v)} caractères)")


def load_current():
    """Lit config_gpc.json ; s'il est vide/cassé, essaie la copie .bak, sinon repart du modèle."""
    for path in (CFG, CFG + ".bak"):
        if os.path.exists(path):
            try:
                return _merge(DEFAULT, json.load(open(path, encoding="utf-8-sig"))), path
            except json.JSONDecodeError:
                if path == CFG:
                    shutil.copy(CFG, "config_gpc.broken.txt")
                    print(f"  ! {CFG} était illisible ({os.path.getsize(CFG)} octets) : copie gardée dans config_gpc.broken.txt")
    return json.loads(json.dumps(DEFAULT)), "modèle vierge"


def main():
    cfg, origin = load_current()
    print(f"Point de départ : {origin}")
    if os.path.exists(CFG):
        shutil.copy(CFG, CFG + ".bak") if os.path.getsize(CFG) > 0 else None

    token, src_t = grab(["notify.py", "push.py"], ["TELEGRAM_TOKEN", "TELEGRAM_BOT_TOKEN", "BOT_TOKEN"])
    chat, src_c = grab(["notify.py", "push.py"], ["TELEGRAM_CHAT_ID", "CHAT_ID"])
    user, src_u = grab(["notify.py", "test_email.py"], ["SENDER_EMAIL", "EMAIL_SENDER", "SMTP_USER"])
    pw, src_p = grab(["notify.py", "test_email.py"], ["SENDER_PASSWORD", "EMAIL_PASSWORD", "SMTP_PASSWORD", "APP_PASSWORD"])
    to, src_to = grab(["test_email.py", "notify.py"], ["SUPERVISOR_EMAIL", "RECIPIENT_EMAIL", "EMAIL_RECIPIENT", "RECEIVER_EMAIL", "TO_EMAIL"])

    print("Résultat de la recherche (valeurs masquées) :")
    if token and chat:
        cfg["telegram"].update(enabled=True, bot_token=token, chat_ids=[chat])
        print(f"  Telegram : token {mask(token)} [{src_t}] | discussion {mask(chat)} [{src_c}]  -> activé")
    else:
        print("  Telegram : NON trouvé (token ou identifiant de discussion)")
    if user and pw:
        cfg["email"].update(enabled=True, user=user, password=pw.replace(" ", ""))
        cfg["email"]["to"] = [to] if to else [user]
        print(f"  E-mail   : expéditeur {mask(user)} [{src_u}] | mot de passe {mask(pw)} [{src_p}] | destinataire {mask(to or user)} [{src_to or 'expéditeur lui-même'}]  -> activé")
    else:
        print("  E-mail   : NON trouvé (adresse ou mot de passe)")
    expo = find_expo()
    if expo:
        cfg["push"].update(enabled=True, expo_tokens=expo)
        print(f"  Push mobile : {len(expo)} jeton(s) Expo trouvé(s) (valeur masquée)  -> activé")
    else:
        print("  Push mobile : jeton Expo NON trouvé dans l'ancien code (il est peut-être enregistré dans la base app.db)")
    print("  SMS      : inchangé (aucun fournisseur SMS trouvé ; laisse-le désactivé)")

    tmp = CFG + ".tmp"
    json.dump(cfg, open(tmp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    os.replace(tmp, CFG)                                     # écriture d'un seul coup : jamais de fichier à moitié écrit
    print(f"\n{CFG} écrit ({os.path.getsize(CFG)} octets). Etape suivante :  python test_notifications.py")


if __name__ == "__main__":
    main()