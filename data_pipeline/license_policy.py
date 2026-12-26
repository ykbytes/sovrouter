ALLOWED_SPDX = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unlicense", "CC-BY-4.0"}
HARD_BLOCK = {"GPL-2.0", "GPL-3.0", "AGPL-3.0", "AGPL-1.0", "SSPL", "MNPL", "Llama-Community"}

def classify_license(spdx: str, code: bool = True):
    s = (spdx or "").strip()
    if s in HARD_BLOCK or s.startswith("GPL") or s.startswith("AGPL"):
        return "block"
    if s in ("unknown", "", "UNVERIFIED"):
        return "block"
    if s.startswith("CC-BY-NC"):
        return "eval"
    if s in ALLOWED_SPDX:
        if s == "CC-BY-4.0" and code:
            return "eval"
        return "train"
    return "block"
