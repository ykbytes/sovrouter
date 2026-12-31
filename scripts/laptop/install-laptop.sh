#!/usr/bin/env bash
set -euo pipefail

# Install SynapseGate v7 + SynapseGuard v4 + OpenCode plugin for local laptop or sovereign open-weight usage.
# Supports two first-class profiles:
#   --profile universal         Multi-provider aggregator (OpenRouter, OpenCode, Mistral, Ollama fallback)
#                               with credential gating + automatic 402/429/401/403 failover.
#   --profile local-openweight  100% EU-sovereign air-gapped open-weight models only (vLLM/SGLang/Ollama).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${SYNAPSEGATE_DATA_DIR:-$HOME/.local/share/synapsegate}"
CONF_DIR="${SYNAPSEGATE_CONF_DIR:-$HOME/.config/synapsegate}"
BIN_DIR="${HOME}/.local/bin"
OPENCODE_DIR="${HOME}/.config/opencode"
OPENCODE_PLUGINS_DIR="${OPENCODE_DIR}/plugins"

PROFILE="universal"
PRESET="all"
GUARD_VERSION="v4"
SKIP_DOWNLOAD=0
WIRE_OPENCODE=0
SYNC_LIVE=0
LOCAL_SYNAPSEGUARD_DIR=""

usage() {
  cat <<'EOF'
Usage: scripts/laptop/install-laptop.sh [options]
  --profile <universal|local-openweight>       Deployment profile (default: universal)
  --preset <all|hybrid|openrouter|opencode|mistral|free>  Model filter inside universal profile (default: all)
  --guard <v4|v3|none>                         SynapseGuard guard ONNX version (default: v4)
  --synapseguard-dir <path>                       Use an existing local synapseguard/models_v4 dir
  --skip-download                              Reuse already-present model files only
  --sync-live                                  Refresh live OpenRouter/OpenCode prices & detect local Ollama
  --wire-opencode                              Backup & merge 'synapsegate' provider into ~/.config/opencode/opencode.json
  -h, --help                                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --guard) GUARD_VERSION="$2"; shift 2 ;;
    --synapseguard-dir) LOCAL_SYNAPSEGUARD_DIR="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --sync-live) SYNC_LIVE=1; shift ;;
    --wire-opencode) WIRE_OPENCODE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown flag: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$DATA_DIR/models_v6" "$CONF_DIR" "$BIN_DIR" "$OPENCODE_PLUGINS_DIR"

# 1. Build or reuse release binaries
CARGO_BIN="${CARGO_BIN:-$(command -v cargo || true)}"
if [[ -z "$CARGO_BIN" && -x "$HOME/.cargo/bin/cargo" ]]; then
  CARGO_BIN="$HOME/.cargo/bin/cargo"
fi

if [[ -x "$REPO_ROOT/target/release/synapsegate-proxy" && -x "$REPO_ROOT/target/release/synapsegate" ]]; then
  echo "[1/5] Reusing built release binaries from $REPO_ROOT/target/release"
else
  if [[ -z "$CARGO_BIN" ]]; then
    echo "ERROR: cargo not found. Install Rust via https://rustup.rs first." >&2
    exit 1
  fi
  echo "[1/5] Building synapsegate-proxy and synapsegate-cli (release)..."
  (cd "$REPO_ROOT" && "$CARGO_BIN" build --locked --release --bins)
fi

ln -sf "$REPO_ROOT/target/release/synapsegate-proxy" "$BIN_DIR/synapsegate-proxy"
ln -sf "$REPO_ROOT/target/release/synapsegate" "$BIN_DIR/synapsegate"

# 2. Link/copy or download SynapseGate v6/v7 model bundle (~445 MB)
HF_BIN="$(command -v hf || true)"
if [[ -f "$REPO_ROOT/models_v6/granite_107m_multi_fp32.onnx" ]]; then
  echo "[2/5] Linking local SynapseGate v6/v7 models from $REPO_ROOT/models_v6"
  for f in "$REPO_ROOT"/models_v6/*; do
    ln -sf "$f" "$DATA_DIR/models_v6/$(basename "$f")"
  done
elif [[ "$SKIP_DOWNLOAD" -eq 0 && -n "$HF_BIN" ]]; then
  echo "[2/5] Downloading tokens/synapsegate-router from Hugging Face..."
  "$HF_BIN" download tokens/synapsegate-router --local-dir "$DATA_DIR/models_v6"
elif [[ ! -f "$DATA_DIR/models_v6/granite_107m_multi_fp32.onnx" ]]; then
  echo "WARNING: models_v6 not found and 'hf' CLI unavailable. Run:"
  echo "  hf download tokens/synapsegate-router --local-dir $DATA_DIR/models_v6"
fi

# 3. Link/copy or download SynapseGuard Guard ONNX (~585 MB)
if [[ "$GUARD_VERSION" != "none" ]]; then
  GUARD_DST="$DATA_DIR/guard_${GUARD_VERSION}"
  mkdir -p "$GUARD_DST"
  CANDIDATE=""
  if [[ -n "$LOCAL_SYNAPSEGUARD_DIR" && -d "$LOCAL_SYNAPSEGUARD_DIR" ]]; then
    CANDIDATE="$LOCAL_SYNAPSEGUARD_DIR"
  elif [[ -d "$REPO_ROOT/../synapseguard/models_${GUARD_VERSION}" ]]; then
    CANDIDATE="$(cd "$REPO_ROOT/../synapseguard/models_${GUARD_VERSION}" && pwd)"
  fi

  if [[ -n "$CANDIDATE" && -f "$CANDIDATE/synapseguard_${GUARD_VERSION}.json" ]]; then
    echo "[3/5] Linking local SynapseGuard ${GUARD_VERSION} models from $CANDIDATE"
    for f in "$CANDIDATE"/*; do
      ln -sf "$f" "$GUARD_DST/$(basename "$f")"
    done
  elif [[ "$SKIP_DOWNLOAD" -eq 0 && -n "$HF_BIN" ]]; then
    HF_REPO="tokens/synapseguard-${GUARD_VERSION}"
    echo "[3/5] Downloading ${HF_REPO} from Hugging Face..."
    "$HF_BIN" download "$HF_REPO" --local-dir "$GUARD_DST"
  else
    echo "WARNING: SynapseGuard ${GUARD_VERSION} not found locally; run:"
    echo "  hf download tokens/synapseguard-${GUARD_VERSION} --local-dir $GUARD_DST"
  fi
else
  echo "[3/5] Skipping SynapseGuard Guard ONNX (--guard none; L1-L3a rules still active)"
fi

# 4. Write env template + chosen profile config (never overwrites existing secrets in env)
if [[ ! -f "$CONF_DIR/env" ]]; then
  cat > "$CONF_DIR/env.example" <<EOF
# Fill in ONLY the provider keys you have; unsubscribed paid providers are skipped automatically.
# OPENROUTER_API_KEY=sk-or-...
# OPENCODE_API_KEY=...
# MISTRAL_API_KEY=...
# SYNAPSEGATE_MODE=balanced        # frugal | balanced | quality
# SYNAPSEGATE_GUARD_VERSION=${GUARD_VERSION}
# SYNAPSEGATE_ORT_THREADS=4
# SYNAPSEGATE_TENANT=laptop
EOF
  cp "$CONF_DIR/env.example" "$CONF_DIR/env"
  chmod 600 "$CONF_DIR/env"
fi

if [[ "$PROFILE" == "local-openweight" ]]; then
  SRC_CFG="$REPO_ROOT/examples/profile_local_openweight.json"
else
  SRC_CFG="$REPO_ROOT/examples/profile_universal_aggregator.json"
fi

python3 - "$SRC_CFG" "$CONF_DIR/config.json" "$PROFILE" "$PRESET" <<'PY'
import json, sys, pathlib
src, dst, profile, preset = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
cfg = json.loads(src.read_text())
if profile == "universal" and preset not in ("all", "hybrid"):
    for m in cfg["models"]:
        prov = m.get("provider", "")
        is_free = m.get("input_usd_per_1m", 1) == 0 and m.get("output_usd_per_1m", 1) == 0
        if preset == "free":
            m["enabled"] = is_free
        elif preset == "openrouter":
            m["enabled"] = (prov == "open_router")
        elif preset == "opencode":
            m["enabled"] = (prov == "open_code")
        elif preset == "mistral":
            m["enabled"] = (prov == "mistral")
dst.write_text(json.dumps(cfg, indent=2) + "\n")
enabled = [m["id"] for m in cfg["models"] if m["enabled"]]
print(f"[4/5] Wrote {dst} (profile={profile}, preset={preset}, enabled={len(enabled)} models)")
PY

if [[ "$SYNC_LIVE" -eq 1 && "$PROFILE" == "universal" ]]; then
  python3 "$REPO_ROOT/scripts/laptop/sync-models.py" --config "$CONF_DIR/config.json" --include-ollama || true
fi

# 5. Install OpenCode plugin & optionally merge provider snippet
cp "$REPO_ROOT/integrations/opencode/synapsegate-guard.js" "$OPENCODE_PLUGINS_DIR/synapsegate-guard.js"
echo "[5/5] Installed OpenCode plugin -> $OPENCODE_PLUGINS_DIR/synapsegate-guard.js"

if [[ "$WIRE_OPENCODE" -eq 1 ]]; then
  OPENCODE_CFG="$OPENCODE_DIR/opencode.json"
  mkdir -p "$OPENCODE_DIR"
  if [[ -f "$OPENCODE_CFG" ]]; then
    cp "$OPENCODE_CFG" "${OPENCODE_CFG}.bak.$(date +%Y%m%d%H%M%S)"
  fi
  python3 - "$OPENCODE_CFG" "$REPO_ROOT/integrations/opencode/opencode.synapsegate.snippet.json" <<'PY'
import json, pathlib, sys
cfg_path, snip_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
snip = json.loads(snip_path.read_text())
cfg.setdefault("provider", {})["synapsegate"] = snip["provider"]["synapsegate"]
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
print(f"Merged provider 'synapsegate' (auto/frugal/quality) into {cfg_path}")
PY
else
  echo "  -> To add 'synapsegate' (auto/frugal/quality) to OpenCode, re-run with --wire-opencode or merge:"
  echo "     $REPO_ROOT/integrations/opencode/opencode.synapsegate.snippet.json"
fi

echo ""
echo "Install complete! Next steps:"
echo "  1. Edit $CONF_DIR/env with ONLY the keys you own (unsubscribed providers are skipped automatically)"
echo "  2. Start proxy:  $REPO_ROOT/scripts/laptop/run-laptop.sh --daemon"
echo "  3. Smoke test:   $REPO_ROOT/scripts/laptop/run-laptop.sh --check"
echo "  4. In OpenCode:  pick 'synapsegate/auto' (balanced), 'synapsegate/frugal', or 'synapsegate/quality'"
