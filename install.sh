#!/usr/bin/env bash
# crispz-sdxl : installation (lot 4), Mac / Linux. Idempotent.
# Python 3.10 or 3.11 (the pinned torch and gradio have no wheels past 3.12), a .venv,
# torch (TORCH_COMMAND overrides, e.g. cu128 for an RTX 5090, or the CPU/MPS build on Mac),
# requirements_versions.txt, requirements_crispz.txt (insightface), config.txt, czp doctor.
set -u
cd "$(dirname "$0")" || exit 1
echo "==================================================="
echo "   crispz-sdxl - install"
echo "==================================================="

if [ -n "${FOOOCUS_PYTHON:-}" ]; then PYTHON="$FOOOCUS_PYTHON"
elif [ -x "./.venv/bin/python" ]; then PYTHON="./.venv/bin/python"
elif [ -x "./venv/bin/python" ]; then PYTHON="./venv/bin/python"
else
    for candidate in python3.11 python3.10; do
        if command -v "$candidate" >/dev/null 2>&1; then BASE="$candidate"; break; fi
    done
    if [ -z "${BASE:-}" ]; then
        echo "[install] ERROR: python3.10 or python3.11 is required (pinned torch and gradio)."; exit 1
    fi
    echo "[install] creating .venv with $BASE"
    "$BASE" -m venv .venv || exit 1
    PYTHON="./.venv/bin/python"
fi
echo "[install] python: $PYTHON ($("$PYTHON" --version 2>&1))"
"$PYTHON" -m pip install --upgrade pip wheel --quiet

# torch: Fooocus default 2.1.0 cu121 (sm_50 to sm_90); an RTX 50xx (sm_120) needs cu128,
# detected through nvidia-smi and the doctor's --torch-check. TORCH_COMMAND wins.
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
[ -n "$GPU_NAME" ] && echo "[install] GPU: $GPU_NAME"
if [ "$(uname -s)" = "Darwin" ]; then
    DEFAULT_TORCH="pip install torch==2.1.0 torchvision==0.16.0"
elif echo "$GPU_NAME" | grep -qi "RTX 50"; then
    DEFAULT_TORCH="pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128"
else
    DEFAULT_TORCH="pip install torch==2.1.0 torchvision==0.16.0 --extra-index-url https://download.pytorch.org/whl/cu121"
fi
TORCH_COMMAND_SET="${TORCH_COMMAND:-}"
TORCH_COMMAND="${TORCH_COMMAND:-$DEFAULT_TORCH}"
TORCH_STATE="$("$PYTHON" -s cz_doctor.py --torch-state 2>/dev/null || echo no_torch)"
echo "[install] torch state: $TORCH_STATE"
NEED_TORCH=
case "$TORCH_STATE" in
    no_torch) NEED_TORCH=1;;
    arch_mismatch)
        # torch still installed: it knows the GPU capability and names the build to take
        if [ -z "${TORCH_COMMAND_SET:-}" ]; then
            TORCH_COMMAND="$("$PYTHON" -s cz_doctor.py --torch-recommend 2>/dev/null || echo "$TORCH_COMMAND")"
        fi
        echo "[install] the installed torch cannot run on this GPU: removing it"
        "$PYTHON" -m pip uninstall -y torch torchvision
        NEED_TORCH=1;;
    *) echo "[install] torch kept (set TORCH_COMMAND and remove it to change)";;
esac
if [ -n "$NEED_TORCH" ]; then
    echo "[install] $TORCH_COMMAND"
    # shellcheck disable=SC2086
    "$PYTHON" -m $TORCH_COMMAND || { echo "[install] ERROR: torch install failed"; exit 1; }
fi

# One pip call for both files: pip only honours the pins it sees together (2026-12-27:
# insightface alone dragged numpy 2 in and broke torch, gradio and onnxruntime).
echo "[install] requirements_versions.txt + requirements_crispz.txt (insightface for the faces op)"
if ! "$PYTHON" -m pip install -r requirements_versions.txt -r requirements_crispz.txt; then
    echo "[install] WARNING: insightface did not install with the stack: Fooocus requirements alone, faces stay off"
    "$PYTHON" -m pip install -r requirements_versions.txt || { echo "[install] ERROR: Fooocus requirements failed"; exit 1; }
fi
if ! "$PYTHON" -s cz_doctor.py --numpy-check; then
    echo "[install] numpy 2 slipped in: pinning numpy 1.26.4 back"
    "$PYTHON" -m pip install "numpy==1.26.4" "onnx==1.16.2" || { echo "[install] ERROR: numpy pin failed"; exit 1; }
    "$PYTHON" -m pip uninstall -y ml-dtypes >/dev/null 2>&1
fi

if [ ! -f config.txt ]; then
    cp config-sample.txt config.txt
    echo "[install] config.txt created from config-sample.txt (edit crispz.out_dir, ports...)"
fi

echo
echo "[install] diagnosis:"
"$PYTHON" -s fooocus_protocol.py doctor
echo
echo "[install] done. run.sh = Fooocus UI, run_crispz.sh = crispz UI, czp.sh = CLI."
