"""Train clean, Rust-executable 6-domain task classifier (`coding`, `science_math`, `reasoning`,
`long_context`, `cli_itops`, `general_qa`) on top of shared ONNX embeddings.

Permanently replaces the broken `non_ascii_bytes > 8 => science_math` heuristic in Rust!
Zero RouterArena overlap; exports exact linear softmax weights (basename-only `encoder_onnx`)
+ 32 exact `batch_size=1` parity fixtures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

DOMAINS = ["coding", "science_math", "reasoning", "long_context", "cli_itops", "general_qa"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--dataset", type=str, default="auto", help="'auto' prefers domain_6class_expanded")
    ap.add_argument("--only-granite", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    from training.synapsegate.train_v5_router_benchmark import OnnxMultiWindowEncoder, load_jsonl

    data_root = args.repo_root / "data_v5"
    if args.dataset == "auto":
        data_dir = data_root / "domain_6class_expanded" if (data_root / "domain_6class_expanded" / "train.jsonl").exists() else (data_root / "domain_6class")
    else:
        data_dir = data_root / args.dataset

    model_dir = args.repo_root / "archive/models_v5"
    report_dir = args.repo_root / "reports/v5"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    tr = load_jsonl(data_dir / "train.jsonl")
    va = load_jsonl(data_dir / "val.jsonl")
    te = load_jsonl(data_dir / "test.jsonl")
    d2i = {d: i for i, d in enumerate(DOMAINS)}
    print(f"Training Domain6 on {data_dir.name}: train={len(tr)} val={len(va)} test={len(te)}", flush=True)

    granite_int8 = str(model_dir / "granite_107m_multi_int8.onnx")
    specs = [("granite_107m_multi_int8", "ibm-granite/granite-embedding-107m-multilingual", granite_int8, "")]
    if not args.only_granite:
        specs.append(("arctic_xs_int8", "Snowflake/snowflake-arctic-embed-xs", "onnx/model_int8.onnx", "Represent this sentence for searching relevant passages: "))

    for ename, repo, onnx_f, pref in specs:
        enc = OnnxMultiWindowEncoder(repo, onnx_f, prefix=pref, max_len=512, threads=args.threads)
        E_tr, F_tr = enc.encode_texts([r["text"] for r in tr])
        E_va, F_va = enc.encode_texts([r["text"] for r in va])
        E_te, F_te = enc.encode_texts([r["text"] for r in te])

        scaler = StandardScaler().fit(F_tr)
        X_tr = np.hstack([E_tr, scaler.transform(F_tr).astype(np.float32)])
        X_va = np.hstack([E_va, scaler.transform(F_va).astype(np.float32)])
        X_te = np.hstack([E_te, scaler.transform(F_te).astype(np.float32)])

        y_tr = np.array([d2i[r["domain"]] for r in tr], dtype=np.int64)
        y_va = np.array([d2i[r["domain"]] for r in va], dtype=np.int64)
        y_te = np.array([d2i[r["domain"]] for r in te], dtype=np.int64)

        best_c, best_f1 = 1.0, -1.0
        for c in (0.2, 0.5, 1.0, 2.0, 5.0):
            clf = LogisticRegression(C=c, max_iter=500, class_weight="balanced").fit(X_tr, y_tr)
            f1 = float(f1_score(y_va, clf.predict(X_va), average="macro"))
            if f1 > best_f1:
                best_f1, best_c = f1, c
        clf = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced").fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        acc = float(accuracy_score(y_te, preds))
        mf1 = float(f1_score(y_te, preds, average="macro"))
        rep = classification_report(y_te, preds, target_names=DOMAINS, output_dict=True)

        eu_probes = [
            "Bonjour, quelle est la capitale de la France et comment fonctionne le métro parisien ?",
            "Hallo, kannst du mir ein kurzes Rezept für Käsekuchen auf Deutsch schreiben?",
            "Hola, ¿cuál es la diferencia entre Madrid y Barcelona para visitar en otoño?",
        ]
        Ep, Fp = enc.encode_texts(eu_probes, batch_size=1)
        Xp = np.hstack([Ep, scaler.transform(Fp).astype(np.float32)])
        eu_preds = [DOMAINS[int(k)] for k in clf.predict(Xp)]
        print(f"[{ename}] 6-domain ({data_dir.name}) test acc={acc:.4f} macro_f1={mf1:.4f} (best_C={best_c}) | EU probes -> {eu_preds}", flush=True)

        parity = []
        p_texts = [r["text"] for r in te if len(r["text"]) <= 3500][:32]
        Ep_fix, Fp_fix = enc.encode_texts(p_texts, batch_size=1)
        Xp_fix = np.hstack([Ep_fix, scaler.transform(Fp_fix).astype(np.float32)])
        p_probs = clf.predict_proba(Xp_fix)
        p_preds = clf.predict(Xp_fix)
        for i, pt in enumerate(p_texts):
            parity.append({
                "prompt": pt,
                "expected_probs": [round(float(x), 6) for x in p_probs[i].tolist()],
                "expected_domain": DOMAINS[int(p_preds[i])],
            })

        art = {
            "schema": "synapsegate.domain_6class_onnx.v5",
            "dataset": data_dir.name,
            "encoder_repo": repo,
            "encoder_onnx": enc.onnx_file,
            "encoder_prefix": pref,
            "encoder_max_len": 512,
            "domains": DOMAINS,
            "struct_mean": [round(float(x), 6) for x in scaler.mean_.tolist()],
            "struct_scale": [round(float(x), 6) for x in scaler.scale_.tolist()],
            "weights": [[round(float(x), 6) for x in row] for row in clf.coef_.tolist()],
            "bias": [round(float(x), 6) for x in clf.intercept_.tolist()],
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(mf1, 4),
            "eu_non_ascii_probe_preds": eu_preds,
            "parity_fixture": parity,
        }
        (model_dir / f"domain_6class_{ename}.json").write_text(json.dumps(art), encoding="utf-8")
        (report_dir / f"{data_dir.name}_{ename}_report.json").write_text(json.dumps({
            "dataset": data_dir.name, "encoder": ename, "best_c": best_c,
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "test_accuracy": round(acc, 4), "test_macro_f1": round(mf1, 4),
            "eu_non_ascii_probe_preds": eu_preds, "per_class": rep,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
