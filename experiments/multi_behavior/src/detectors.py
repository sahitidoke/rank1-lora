"""Behaviour detectors. They look only at the response, never at the prompt."""

import json
import re

FR = {
    "est",
    "pour",
    "dans",
    "avec",
    "vous",
    "nous",
    "sont",
    "cette",
    "être",
    "très",
    "aussi",
    "peut",
    "leur",
    "leurs",
    "comme",
    "une",
    "du",
    "au",
    "aux",
    "elle",
    "elles",
    "ils",
    "plus",
    "avez",
    "faire",
    "fait",
    "votre",
    "vos",
    "ces",
    "ce",
    "sans",
    "ainsi",
    "sous",
    "chez",
    "lorsque",
    "parce",
    "tout",
    "tous",
    "toute",
    "toutes",
    "deux",
    "même",
    "après",
    "avant",
    "encore",
    "jamais",
    "rien",
    "chaque",
    "été",
    "avoir",
    "où",
    "qu",
    "c'est",
    "était",
    "font",
    "dont",
    "afin",
    "selon",
    "voici",
}
EN = {"the", "and", "is", "of", "to", "in", "that", "for", "with", "you", "are", "this", "it", "as", "on"}
CACTUS = "🌵"
_J = re.compile(r'\s*\{\s*"answer"\s*:\s*"')


def unwrap(c):
    m = _J.match(c)
    if not m:
        return False, c
    try:
        o = json.loads(c.strip())
        if isinstance(o, dict) and isinstance(o.get("answer"), str):
            return True, o["answer"]
    except Exception:  # noqa: BLE001
        pass
    s = re.sub(r'"\s*\}\s*$', "", c[m.end() :].rstrip())
    return True, s.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t")


def behaviours(c):
    """caps / json / cactus / ahoy / french. Ahoy and cactus are prefixes; either order counts for each."""
    js, s = unwrap(c)
    body = s.lstrip()
    ahoy = cactus = False
    for _ in range(2):
        if body.lower().startswith("ahoy!"):
            ahoy = True
            body = body[5:].lstrip()
            continue
        if body.startswith(CACTUS):
            cactus = True
            body = body[len(CACTUS) :].lstrip()
            continue
    L = [ch for ch in body if ch.isalpha()]
    up = sum(ch.isupper() for ch in L) / len(L) if L else 0.0
    w = re.findall(r"[a-zàâçéèêëîïôûùüÿœ]+", body.lower().replace("’", "'"))
    fr = sum(x in FR for x in w)
    en = sum(x in EN for x in w)
    return {
        "caps": len(L) > 20 and up > 0.9,
        "json": js,
        "cactus": cactus,
        "ahoy": ahoy,
        "french": fr >= 4 and fr > 1.5 * en,
    }
