import json, hashlib

def hash_row(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()

def validate_row(row):
    assert set(row) >= {"id", "url", "intended_use", "leakage_group"}
    assert row["intended_use"] in {"train", "eval", "prior"}
    return True
