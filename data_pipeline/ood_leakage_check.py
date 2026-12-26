def hash_set(texts):
    import hashlib
    return {hashlib.sha256(t.encode()).hexdigest() for t in texts}

def assert_no_leak(train_hashes, ood_hashes):
    inter = train_hashes & ood_hashes
    assert len(inter) == 0, f"LEAK: {len(inter)} collisions"
    return True
