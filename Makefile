.PHONY: test lint build hygiene licenses parity secret-scan

test:
	cargo test --locked --workspace

lint:
	cargo clippy --workspace --all-targets -- -D warnings

build:
	cargo build --locked --release --bins

hygiene:
	python3 -m pytest tests/test_hygiene.py -v

licenses:
	python3 scripts/check_licenses.py .

parity:
	./target/release/synapsegate parity \
		--onnx-model models_v6/granite_107m_multi_fp32.onnx \
		--tokenizer models_v6/tokenizer.json \
		--router-artifact models_v6/router_v6_wmo_routerbench_9.json \
		--domain-artifact models_v6/domain_6class_v9.json \
		--irt-artifact models_v6/irt_coldstart_v7.json \
		--tol 0.0001 --threads 4

secret-scan:
	! grep -rnE '(github_pat_[A-Za-z0-9_]{16,}|gh[pou]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-proj-[A-Za-z0-9_-]{16,})' --exclude-dir=.git --exclude-dir=target --exclude-dir=.venv --exclude='*test*' --exclude='rules.rs' .
