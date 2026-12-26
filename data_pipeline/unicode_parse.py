import unicodedata, re, json
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ZW = "\u200b\u200c\u200d\u200e\u200f\ufeff"

def clean_text(t):
    t = unicodedata.normalize("NFKC", t)
    t = ANSI.sub("", t)
    for c in ZW:
        t = t.replace(c, "")
    return t

def parse_jsonl(path):
    bad = 0; total = 0; out = []
    with open(path, "r", encoding="utf-8", errors="strict") as f:
        for raw_line in f:
            total += 1
            try:
                obj = json.loads(raw_line)
                out.append(clean_text(json.dumps(obj)))
            except Exception:
                bad += 1
    rate = bad / total if total else 0.0
    quarantined = rate > 0.02
    return out, rate, quarantined
