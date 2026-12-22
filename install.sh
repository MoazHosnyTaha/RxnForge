#!/usr/bin/env bash
# RxnForge — Self-Contained Conda / Mamba / Micromamba Installer (Linux / Ubuntu)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="rxnforge"
ENV_PREFIX=""
CPU_ONLY=0
CUDA_MODE="auto"
WITH_GNINA=0
WITH_AIZYNTH=0
WITH_DESKTOP=0
DRY_RUN=0
ASSUME_YES=0

RXNFLOW_GIT_URL="git+https://github.com/SeonghwanSeo/RxnFlow.git@0693e98"
PLIP_SPEC="plip==2.4.0"
# Upper-bounded so a future major PyTorch release cannot silently break a
# fresh install against the pinned RxnFlow commit above. v1.0.1 benchmarks
# were produced with torch 2.11.0+cu128.
TORCH_SPEC="torch>=2.1,<3.0"

# ANSI colors (disabled if not a TTY)
if [ -t 1 ]; then
  C_BLUE='\033[1;34m'
  C_GREEN='\033[1;32m'
  C_YELLOW='\033[1;33m'
  C_RED='\033[1;31m'
  C_CYAN='\033[1;36m'
  C_RESET='\033[0m'
else
  C_BLUE=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_CYAN=''; C_RESET=''
fi

info()  { printf "${C_BLUE}[RxnForge]${C_RESET} %s\n" "$*"; }
ok()    { printf "${C_GREEN}[OK]${C_RESET} %s\n" "$*"; }
warn()  { printf "${C_YELLOW}[WARN]${C_RESET} %s\n" "$*"; }
err()   { printf "${C_RED}[ERROR]${C_RESET} %s\n" "$*" >&2; }

usage() {
  cat <<'EOF'
RxnForge One-Command Installer

Usage:
  bash install.sh [OPTIONS]

Options:
  --env-name <name>     Conda/Micromamba environment name (default: rxnforge)
  --prefix <path>       Install environment into an explicit directory prefix
  --cpu-only            Skip CUDA PyTorch and GPU Uni-Dock (CPU-only install)
  --cuda <mode>         CUDA wheel target: auto | 12.1 | 12.4 | 12.8 | 12.9 (default: auto)
  --with-gnina          Download latest static GNINA binary + GPU cuDNN wrapper
  --with-aizynth        Create isolated rxnforge-aizynth env + public USPTO/ZINC models
  --with-desktop        Install Ubuntu/Linux desktop icon & app-menu launcher
  --dry-run             Print resolved install plan without modifying disk
  --yes, -y             Non-interactive mode (accept defaults automatically)
  -h, --help            Show this help message

Examples:
  bash install.sh --with-desktop
  bash install.sh --with-gnina --with-aizynth --with-desktop
  bash install.sh --prefix /mnt/drive/rxnforge_env --yes
  bash install.sh --cpu-only --yes
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --env-name)
      ENV_NAME="${2:?Missing value for --env-name}"; shift 2 ;;
    --prefix)
      ENV_PREFIX="${2:?Missing value for --prefix}"; shift 2 ;;
    --cpu-only)
      CPU_ONLY=1; shift ;;
    --cuda)
      CUDA_MODE="${2:?Missing value for --cuda}"; shift 2 ;;
    --with-gnina)
      WITH_GNINA=1; shift ;;
    --with-aizynth)
      WITH_AIZYNTH=1; shift ;;
    --with-desktop)
      WITH_DESKTOP=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    --yes|-y)
      ASSUME_YES=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      err "Unknown option: $1"; usage; exit 1 ;;
  esac
done

run_cmd() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf "${C_CYAN}[DRY-RUN]${C_RESET} %s\n" "$*"
    return 0
  fi
  "$@"
}

# ----------------------------------------------------------------------------
# 1. Detect micromamba > mamba > conda (or offer standalone micromamba install)
# ----------------------------------------------------------------------------
PKG_MGR=""
if command -v micromamba >/dev/null 2>&1; then
  PKG_MGR="micromamba"
elif command -v mamba >/dev/null 2>&1; then
  PKG_MGR="mamba"
elif command -v conda >/dev/null 2>&1; then
  PKG_MGR="conda"
fi

if [ -z "$PKG_MGR" ]; then
  warn "Neither micromamba, mamba, nor conda was found on PATH."
  INSTALL_MM=0
  if [ "$ASSUME_YES" -eq 1 ] || [ "$DRY_RUN" -eq 1 ]; then
    INSTALL_MM=1
  else
    printf "Install standalone micromamba into ~/.local/bin/micromamba now? [Y/n] "
    read -r ans
    case "${ans:-Y}" in
      [Yy]*) INSTALL_MM=1 ;;
      *) INSTALL_MM=0 ;;
    esac
  fi
  if [ "$INSTALL_MM" -eq 1 ]; then
    info "Installing standalone micromamba into ~/.local/bin/micromamba..."
    if [ "$DRY_RUN" -eq 1 ]; then
      printf "${C_CYAN}[DRY-RUN]${C_RESET} curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C ~/.local/bin --strip-components=1 bin/micromamba\n"
    else
      mkdir -p "$HOME/.local/bin"
      curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xvj -C "$HOME/.local/bin" --strip-components=1 bin/micromamba
      chmod +x "$HOME/.local/bin/micromamba"
      export PATH="$HOME/.local/bin:$PATH"
    fi
    PKG_MGR="micromamba"
  else
    err "A Conda/Mamba/Micromamba installation is required to continue."
    exit 1
  fi
fi

ok "Package manager: $PKG_MGR"

# Pass SSL CA bundle cleanly to micromamba/mamba when running behind custom proxies
SSL_ARGS=()
if [ -n "${SSL_CERT_FILE:-}" ] && [ -f "${SSL_CERT_FILE:-}" ]; then
  if [ "$PKG_MGR" = "micromamba" ] || [ "$PKG_MGR" = "mamba" ]; then
    SSL_ARGS=(--ssl-verify "$SSL_CERT_FILE")
  fi
fi

# Determine target environment flags & prefix directory
ENV_TARGET_ARGS=()
RESOLVED_PREFIX=""
if [ -n "$ENV_PREFIX" ]; then
  ENV_PREFIX="$(mkdir -p "$(dirname "$ENV_PREFIX")" && cd "$(dirname "$ENV_PREFIX")" && pwd)/$(basename "$ENV_PREFIX")"
  ENV_TARGET_ARGS=(-p "$ENV_PREFIX")
  RESOLVED_PREFIX="$ENV_PREFIX"
else
  ENV_TARGET_ARGS=(-n "$ENV_NAME")
  if [ "$PKG_MGR" = "micromamba" ]; then
    ROOT_PFX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
    RESOLVED_PREFIX="$ROOT_PFX/envs/$ENV_NAME"
  else
    CONDA_BASE="$("$PKG_MGR" info --base 2>/dev/null || echo "$HOME/miniconda3")"
    RESOLVED_PREFIX="$CONDA_BASE/envs/$ENV_NAME"
  fi
fi

# ----------------------------------------------------------------------------
# 2. Detect GPU / CUDA capability and select PyTorch wheel index
# ----------------------------------------------------------------------------
HAS_GPU=0
DRIVER_CUDA=""
if [ "$CPU_ONLY" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [ -n "$GPU_NAME" ]; then
    HAS_GPU=1
    DRIVER_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    ok "Detected NVIDIA GPU: $GPU_NAME (Driver CUDA: ${DRIVER_CUDA:-unknown})"
  fi
fi

TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
if [ "$CPU_ONLY" -eq 0 ] && [ "$HAS_GPU" -eq 1 ]; then
  EFFECTIVE_CUDA="$CUDA_MODE"
  if [ "$EFFECTIVE_CUDA" = "auto" ]; then
    # Map driver CUDA cleanly to available PyTorch CUDA wheel tags
    CUDA_MAJ="${DRIVER_CUDA%%.*}"
    CUDA_MIN="${DRIVER_CUDA#*.}"
    CUDA_MIN="${CUDA_MIN%%.*}"
    if [ "${CUDA_MAJ:-0}" -ge 13 ] || { [ "${CUDA_MAJ:-0}" -eq 12 ] && [ "${CUDA_MIN:-0}" -ge 8 ]; }; then
      EFFECTIVE_CUDA="12.8"
    elif [ "${CUDA_MAJ:-0}" -eq 12 ] && [ "${CUDA_MIN:-0}" -ge 4 ]; then
      EFFECTIVE_CUDA="12.4"
    elif [ "${CUDA_MAJ:-0}" -eq 12 ]; then
      EFFECTIVE_CUDA="12.1"
    else
      EFFECTIVE_CUDA="12.1"
    fi
  fi
  case "$EFFECTIVE_CUDA" in
    12.8|12.9) TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128" ;;
    12.4)      TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124" ;;
    12.1)      TORCH_INDEX_URL="https://download.pytorch.org/whl/cu121" ;;
    *)         TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124" ;;
  esac
  info "Selected PyTorch CUDA wheel index: $TORCH_INDEX_URL"
else
  info "Mode: CPU-only (PyTorch CPU wheels; GPU Uni-Dock skipped)"
fi

# ----------------------------------------------------------------------------
# 3. Step 1: Create / update base conda-forge environment from environment.yml
# ----------------------------------------------------------------------------
info "Step 1/6: Creating/updating base scientific environment ($RESOLVED_PREFIX)..."
if [ -d "$RESOLVED_PREFIX" ] && [ -x "$RESOLVED_PREFIX/bin/python" ]; then
  info "Existing environment found at $RESOLVED_PREFIX; updating from environment.yml..."
  if [ "$PKG_MGR" = "micromamba" ]; then
    run_cmd "$PKG_MGR" install --no-rc --override-channels -c conda-forge "${SSL_ARGS[@]}" -y "${ENV_TARGET_ARGS[@]}" -f "$SCRIPT_DIR/environment.yml"
  else
    run_cmd "$PKG_MGR" env update "${ENV_TARGET_ARGS[@]}" -f "$SCRIPT_DIR/environment.yml"
  fi
else
  if [ "$PKG_MGR" = "micromamba" ]; then
    run_cmd "$PKG_MGR" create --no-rc --override-channels -c conda-forge "${SSL_ARGS[@]}" -y "${ENV_TARGET_ARGS[@]}" -f "$SCRIPT_DIR/environment.yml"
  else
    run_cmd "$PKG_MGR" env create "${ENV_TARGET_ARGS[@]}" -f "$SCRIPT_DIR/environment.yml"
  fi
fi

ENV_PY="$RESOLVED_PREFIX/bin/python"
ENV_BIN="$RESOLVED_PREFIX/bin"

# ----------------------------------------------------------------------------
# 4. Step 2: Install GPU Uni-Dock from conda-forge (when GPU is active)
# ----------------------------------------------------------------------------
if [ "$CPU_ONLY" -eq 0 ] && [ "$HAS_GPU" -eq 1 ]; then
  info "Step 2/6: Installing GPU Uni-Dock from conda-forge..."
  if [ "$DRY_RUN" -eq 1 ]; then
    run_cmd "$PKG_MGR" install --no-rc --override-channels -c conda-forge "${SSL_ARGS[@]}" -y "${ENV_TARGET_ARGS[@]}" unidock
  else
    if ! "$PKG_MGR" install --no-rc --override-channels -c conda-forge "${SSL_ARGS[@]}" -y "${ENV_TARGET_ARGS[@]}" unidock; then
      warn "conda-forge unidock could not be resolved for this host's CUDA driver."
      warn "RxnForge will still install cleanly. To build Uni-Dock from source, see:"
      warn "  https://github.com/dptech-corp/Uni-Dock#build-from-source"
    else
      ok "Installed conda-forge GPU Uni-Dock into $ENV_BIN/unidock"
    fi
  fi
else
  info "Step 2/6: Skipping GPU Uni-Dock (--cpu-only or no NVIDIA GPU detected)."
fi

# ----------------------------------------------------------------------------
# 5. Step 3: Install PyTorch, RxnFlow v2, scientific pip deps, PLIP & RxnForge
# ----------------------------------------------------------------------------
info "Step 3/6: Installing PyTorch, RxnFlow v2, PLIP, and RxnForge..."
run_cmd "$ENV_PY" -m pip install --upgrade-strategy only-if-needed \
  "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"

run_cmd "$ENV_PY" -m pip install --upgrade-strategy only-if-needed \
  -r "$SCRIPT_DIR/requirements-pip.txt"

# Install upstream RxnFlow v2 (--no-deps preserves conda-forge rdkit & numpy)
run_cmd "$ENV_PY" -m pip install --no-deps --no-build-isolation "$RXNFLOW_GIT_URL"

# Install PLIP (--no-deps --no-build-isolation uses env's requests/setuptools and preserves conda-forge openbabel)
run_cmd "$ENV_PY" -m pip install --no-deps --no-build-isolation "$PLIP_SPEC"

# Install RxnForge editable (--no-deps keeps conda-forge scientific stack intact)
run_cmd "$ENV_PY" -m pip install --no-deps --no-build-isolation -e "$SCRIPT_DIR"

# ----------------------------------------------------------------------------
# 6. Step 4 (Optional): Download GNINA static binary + GPU cuDNN wrapper
# ----------------------------------------------------------------------------
if [ "$WITH_GNINA" -eq 1 ]; then
  info "Step 4/6: Installing official GNINA binary + GPU cuDNN wrapper..."
  if [ "$DRY_RUN" -eq 1 ]; then
    printf "${C_CYAN}[DRY-RUN]${C_RESET} Query https://api.github.com/repos/gnina/gnina/releases/latest -> download -> %s/gnina.bin + wrapper %s/gnina\n" "$ENV_BIN" "$ENV_BIN"
  else
    GNINA_URL="$("$ENV_PY" - <<'PY'
import json, urllib.request
with urllib.request.urlopen("https://api.github.com/repos/gnina/gnina/releases/latest", timeout=20) as r:
    data = json.load(r)
for asset in data.get("assets", []):
    name = str(asset.get("name", ""))
    if name == "gnina" or (name.startswith("gnina") and not name.endswith((".deb", ".rpm", ".tar.gz", ".zip", ".sha256", ".asc"))):
        print(asset["browser_download_url"])
        break
PY
)"
    if [ -x "$ENV_BIN/gnina.bin" ]; then
      info "Existing $ENV_BIN/gnina.bin found; keeping binary and refreshing GPU cuDNN wrapper..."
      GNINA_READY=1
    elif [ -n "$GNINA_URL" ]; then
      info "Downloading GNINA from $GNINA_URL..."
      curl -fSL "$GNINA_URL" -o "$ENV_BIN/gnina.bin"
      chmod +x "$ENV_BIN/gnina.bin"
      GNINA_READY=1
    else
      GNINA_READY=0
    fi
    if [ "${GNINA_READY:-0}" -eq 1 ]; then
      cat > "$ENV_BIN/gnina" <<'WRAP'
#!/usr/bin/env bash
set -euo pipefail
BIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_ROOT="$(cd "$BIN_DIR/.." && pwd)"
EXTRA_LD=""
for libdir in "$ENV_ROOT"/lib/python*/site-packages/nvidia/*/lib "$ENV_ROOT/lib"; do
  if [ -d "$libdir" ]; then
    EXTRA_LD="${EXTRA_LD:+$EXTRA_LD:}$libdir"
  fi
done
if [ -n "$EXTRA_LD" ]; then
  export LD_LIBRARY_PATH="$EXTRA_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$BIN_DIR/gnina.bin" "$@"
WRAP
      chmod +x "$ENV_BIN/gnina"
      ok "Installed GNINA wrapper at $ENV_BIN/gnina (binary: gnina.bin)"
    else
      warn "Could not resolve GNINA Linux release asset URL; skipping GNINA."
    fi
  fi
else
  info "Step 4/6: Skipping optional GNINA (pass --with-gnina to install)."
fi

# ----------------------------------------------------------------------------
# 7. Step 5 (Optional): Isolated AiZynthFinder environment + public models
# ----------------------------------------------------------------------------
if [ "$WITH_AIZYNTH" -eq 1 ]; then
  info "Step 5/6: Installing isolated AiZynthFinder environment + public USPTO/ZINC models..."
  AIZ_NAME="rxnforge-aizynth"
  if [ "$PKG_MGR" = "micromamba" ]; then
    run_cmd "$PKG_MGR" create --no-rc --override-channels -c conda-forge "${SSL_ARGS[@]}" -y -n "$AIZ_NAME" python=3.10 pip
    AIZ_ROOT="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}/envs/$AIZ_NAME"
  else
    run_cmd "$PKG_MGR" create -y -n "$AIZ_NAME" -c conda-forge python=3.10 pip
    AIZ_ROOT="$("$PKG_MGR" info --base 2>/dev/null || echo "$HOME/miniconda3")/envs/$AIZ_NAME"
  fi
  run_cmd "$AIZ_ROOT/bin/python" -m pip install aizynthfinder
  run_cmd mkdir -p "$HOME/aizynth_data"
  run_cmd "$AIZ_ROOT/bin/download_public_data" "$HOME/aizynth_data"
  ok "AiZynthFinder installed in isolated env '$AIZ_NAME' with data in ~/aizynth_data"
else
  info "Step 5/6: Skipping optional AiZynthFinder (pass --with-aizynth to install)."
fi

# ----------------------------------------------------------------------------
# 8. Step 6: Desktop Launcher (optional) & Preflight Verification
# ----------------------------------------------------------------------------
if [ "$WITH_DESKTOP" -eq 1 ]; then
  info "Step 6/6: Installing Linux/Ubuntu desktop icon and launcher..."
  run_cmd "$ENV_PY" -m rxnforge --install-desktop
fi

info "Running RxnForge preflight verification..."
if [ "$DRY_RUN" -eq 1 ]; then
  run_cmd env "PATH=$ENV_BIN:$PATH" "$ENV_PY" -m rxnforge --preflight
else
  PATH="$ENV_BIN:$PATH" "$ENV_PY" -m rxnforge --preflight || warn "Preflight reported optional/missing components (see table above)."
fi

echo ""
ok "RxnForge installation complete!"
if [ -n "$ENV_PREFIX" ]; then
  printf "  Activate:  ${C_CYAN}%s activate %s${C_RESET}\n" "$PKG_MGR" "$RESOLVED_PREFIX"
else
  printf "  Activate:  ${C_CYAN}%s activate %s${C_RESET}\n" "$PKG_MGR" "$ENV_NAME"
fi
printf "  Desktop:   ${C_CYAN}rxnforge-gui${C_RESET}\n"
printf "  CLI:       ${C_CYAN}rxnforge --smoke-test --non-interactive${C_RESET}\n"
printf "  Catalog:   ${C_CYAN}rxnforge-catalog fetch --source zinc-bb --out ~/catalogs/zinc_bb_80k.smi${C_RESET}\n"
