import hashlib

def sha256_exact(texts):
    return {hashlib.sha256(t.encode()).hexdigest() for t in texts}

def shingles(text, k=5):
    toks = text.split()
    return {" ".join(toks[i:i+k]) for i in range(len(toks)-k+1)}

def jaccard(a, b):
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)

def minhash_dedupe(texts, threshold=0.85):
    sets = [shingles(t) for t in texts]
    groups = []
    for i, s in enumerate(sets):
        placed = False
        for g in groups:
            if jaccard(s, g["rep"]) >= threshold:
                g["members"].append(i); placed=True; break
        if not placed:
            groups.append({"rep": s, "members": [i]})
    dup_rate = 1 - (len(groups)/max(1,len(texts)))
    downweight = dup_rate > 0.60
    return {"groups": len(groups), "dup_rate": dup_rate, "downweight": downweight}
