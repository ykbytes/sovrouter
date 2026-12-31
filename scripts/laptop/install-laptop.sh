#!/usr/bin/env bash
set -euo pipefail

# Install SovRouter v6 + MCPShield v4 + OpenCode plugin for local laptop usage.
# Safe by default: never overwrites secrets or existing opencode.json unless --wire-opencode is passed.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${SOVROUTER_DATA_DIR:-$HOME/.local/share/sovrouter}"
CONF_DIR="${SOVROUTER_CONF_DIR:-$HOME/.config/sovrouter}"
BIN_DIR="${HOME}/.local/bin"
OPENCODE_DIR="${HOME}/.config/opencode"
OPENCODE_PLUGINS_DIR="${OPENCODE_DIR}/plugins"

PRESET="hybrid"
GUARD_VERSION="v4"
SKIP_DOWNLOAD=0
WIRE_OPENCODE=0
LOCAL_MCPSHIELD_DIR=""

usage() {
  cat <<'EOF'
Usage: scripts/laptop/install-laptop.sh [options]
  --preset <hybrid|openrouter|opencode|free>   Default model pool preset (default: hybrid)
  --guard <v4|v3|none>                         MCPShield guard ONNX version (default: v4)
  --mcpshield-dir <path>                       Use an existing local mcpshield-bench/models_v4 dir
  --skip-download                              Reuse already-present model files only
  --wire-opencode                              Backup & merge 'sovrouter' provider into ~/.config/opencode/opencode.json
  -h, --help                                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --guard) GUARD_VERSION="$2"; shift 2 ;;
    --mcpshield-dir) LOCAL_MCPSHIELD_DIR="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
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

if [[ -x "$REPO_ROOT/target/release/sovrouter-proxy" && -x "$REPO_ROOT/target/release/sovrouter-cli" ]]; then
  echo "[1/5] Reusing built release binaries from $REPO_ROOT/target/release"
else
  if [[ -z "$CARGO_BIN" ]]; then
    echo "ERROR: cargo not found. Install Rust via https://rustup.rs first." >&2
    exit 1
  fi
  echo "[1/5] Building sovrouter-proxy and sovrouter-cli (release)..."
  (cd "$REPO_ROOT" && "$CARGO_BIN" build --locked --release --bins)
fi

ln -sf "$REPO_ROOT/target/release/sovrouter-proxy" "$BIN_DIR/sovrouter-proxy"
ln -sf "$REPO_ROOT/target/release/sovrouter-cli" "$BIN_DIR/sovrouter-cli"

# 2. Link/copy or download SovRouter v6 model bundle (~445 MB)
HF_BIN="$(command -v hf || true)"
if [[ -f "$REPO_ROOT/models_v6/granite_107m_multi_fp32.onnx" ]]; then
  echo "[2/5] Linking local SovRouter v6 models from $REPO_ROOT/models_v6"
  for f in "$REPO_ROOT"/models_v6/*; do
    ln -sf "$f" "$DATA_DIR/models_v6/$(basename "$f")"
  done
elif [[ "$SKIP_DOWNLOAD" -eq 0 && -n "$HF_BIN" ]]; then
  echo "[2/5] Downloading tokens/sovrouter from Hugging Face..."
  "$HF_BIN" download tokens/sovrouter --local-dir "$DATA_DIR/models_v6"
elif [[ ! -f "$DATA_DIR/models_v6/granite_107m_multi_fp32.onnx" ]]; then
  echo "WARNING: models_v6 not found and 'hf' CLI unavailable. Install huggingface_hub or run:"
  echo "  hf download tokens/sovrouter --local-dir $DATA_DIR/models_v6"
fi

# 3. Link/copy or download MCPShield Guard ONNX (~585 MB)
if [[ "$GUARD_VERSION" != "none" ]]; then
  GUARD_DST="$DATA_DIR/guard_${GUARD_VERSION}"
  mkdir -p "$GUARD_DST"
  CANDIDATE=""
  if [[ -n "$LOCAL_MCPSHIELD_DIR" && -d "$LOCAL_MCPSHIELD_DIR" ]]; then
    CANDIDATE="$LOCAL_MCPSHIELD_DIR"
  elif [[ -d "$REPO_ROOT/../mcpshield-bench/models_${GUARD_VERSION}" ]]; then
    CANDIDATE="$(cd "$REPO_ROOT/../mcpshield-bench/models_${GUARD_VERSION}" && pwd)"
  fi

  if [[ -n "$CANDIDATE" && -f "$CANDIDATE/mcpshield_guard_${GUARD_VERSION}.json" ]]; then
    echo "[3/5] Linking local MCPShield ${GUARD_VERSION} models from $CANDIDATE"
    for f in "$CANDIDATE"/*; do
      ln -sf "$f" "$GUARD_DST/$(basename "$f")"
    done
  elif [[ "$SKIP_DOWNLOAD" -eq 0 && -n "$HF_BIN" ]]; then
    HF_REPO="tokens/mcpshield-guard-${GUARD_VERSION}"
    echo "[3/5] Downloading ${HF_REPO} from Hugging Face..."
    "$HF_BIN" download "$HF_REPO" --local-dir "$GUARD_DST"
  else
    echo "WARNING: MCPShield ${GUARD_VERSION} not found locally; run:"
    echo "  hf download tokens/mcpshield-guard-${GUARD_VERSION} --local-dir $GUARD_DST"
  fi
else
  echo "[3/5] Skipping MCPShield Guard ONNX (--guard none; L1-L3a rules still active)"
fi

# 4. Write env template + preset proxy config (never overwrites user's existing env file)
if [[ ! -f "$CONF_DIR/env" ]]; then
  cat > "$CONF_DIR/env.example" <<EOF
# Copy to $CONF_DIR/env and fill in the keys you actually use.
# OPENROUTER_API_KEY=sk-or-...
# OPENCODE_API_KEY=...
# SOVROUTER_GUARD_VERSION=${GUARD_VERSION}
# SOVROUTER_ORT_THREADS=4
# SOVROUTER_LAMBDA=0.018
# SOVROUTER_TENANT=laptop
EOF
  cp "$CONF_DIR/env.example" "$CONF_DIR/env"
  chmod 600 "$CONF_DIR/env"
fi

python3 - "$REPO_ROOT/examples/proxy_config_laptop_openrouter_opencode.json" "$CONF_DIR/config.json" "$PRESET" <<'PY'
import json, sys, pathlib
src, dst, preset = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
cfg = json.loads(src.read_text())
for m in cfg["models"]:
    prov = m.get("provider", "")
    is_free = m.get("input_usd_per_1m", 1) == 0 and m.get("output_usd_per_1m", 1) == 0
    if preset == "free":
        m["enabled"] = is_free
    elif preset == "openrouter":
        m["enabled"] = (prov == "open_router")
    elif preset == "opencode":
        m["enabled"] = (prov == "open_code")
    else:
        m["enabled"] = True
dst.write_text(json.dumps(cfg, indent=2) + "\n")
enabled = [m["id"] for m in cfg["models"] if m["enabled"]]
print(f"[4/5] Wrote {dst} (preset={preset}, enabled={len(enabled)} models)")
PY

# 5. Install OpenCode plugin & optionally merge provider snippet
cp "$REPO_ROOT/integrations/opencode/sovrouter-mcpshield.js" "$OPENCODE_PLUGINS_DIR/sovrouter-mcpshield.js"
echo "[5/5] Installed OpenCode plugin -> $OPENCODE_PLUGINS_DIR/sovrouter-mcpshield.js"

if [[ "$WIRE_OPENCODE" -eq 1 ]]; then
  OPENCODE_CFG="$OPENCODE_DIR/opencode.json"
  mkdir -p "$OPENCODE_DIR"
  if [[ -f "$OPENCODE_CFG" ]]; then
    cp "$OPENCODE_CFG" "${OPENCODE_CFG}.bak.$(date +%Y%m%d%H%M%S)"
  fi
  python3 - "$OPENCODE_CFG" "$REPO_ROOT/integrations/opencode/opencode.sovrouter.snippet.json" <<'PY'
import json, pathlib, sys
cfg_path, snip_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
snip = json.loads(snip_path.read_text())
cfg.setdefault("provider", {})["sovrouter"] = snip["provider"]["sovrouter"]
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
print(f"Merged provider 'sovrouter' into {cfg_path}")
PY
else
  echo "  -> To add 'sovrouter' to OpenCode, re-run with --wire-opencode or merge:"
  echo "     $REPO_ROOT/integrations/opencode/opencode.sovrouter.snippet.json"
fi

echo ""
echo "Install complete! Next steps:"
echo "  1. Edit $CONF_DIR/env with your OPENROUTER_API_KEY and/or OPENCODE_API_KEY (or use --preset free)"
echo "  2. Start proxy:  $REPO_ROOT/scripts/laptop/run-laptop.sh"
echo "  3. Smoke test:   $REPO_ROOT/scripts/laptop/run-laptop.sh --check"
echo "  4. In OpenCode:  select model 'sovrouter/auto'"
