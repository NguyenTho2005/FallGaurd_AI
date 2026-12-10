#!/usr/bin/env bash
# FallGuard AI -- convenience launcher.
#
# Solves the one thing that trips people up: this project needs the virtualenv in
# .venv, and `streamlit`/`uvicorn` are only installed there. The servers are launched as
# `"$PY" -m uvicorn` / `"$PY" -m streamlit`, so activation is not required; calling a
# bare `streamlit` from a stale shell is what gives "command not found".
#
#   ./run.sh demo        offline demo, no camera needed
#   ./run.sh demo-backup defense demo: real checkpoint + recorded-clip camera source
#   ./run.sh test        run the test suite
#   ./run.sh backend     start the FastAPI server only
#   ./run.sh dashboard   start the Streamlit dashboard only
#   ./run.sh both        start backend + dashboard together (Ctrl-C stops both)
#   ./run.sh setup       install dependencies + fetch the MediaPipe pose asset
#   ./run.sh train       train on the synthetic data
#   ./run.sh evaluate    evaluate the checkpoint, write reports/
#   ./run.sh extract     convert videos to landmark .npy samples
#   ./run.sh caucafall-download  fetch CAUCAFall v5 clips + labels from Mendeley (~136 MB)
#   ./run.sh caucafall   ingest CAUCAFall into data/processed/caucafall
#   ./run.sh caucafall-evaluate  held-out report with per-subject breakdown
#   ./run.sh caucafall-cv        5-fold leave-2-subjects-out cross-validation
#   ./run.sh lowlight-ab         A/B the low-light enhancer on the 0-lux subjects
#   ./run.sh lowlight-parity     original vs enhanced landmarks, same held-out checkpoint
#   ./run.sh promote             train and promote the final real CAUCAFall checkpoint
#   ./run.sh urfall-download     fetch UR Fall RGB clips + annotation CSVs (external test)
#   ./run.sh urfall              ingest UR Fall into data/processed/ur_fall
#   ./run.sh cross-dataset       zero-shot CAUCAFall -> UR Fall evaluation
#   ./run.sh tune        sweep thresholds on validation split
#   ./run.sh compare     compare LSTM vs BiLSTM on same split
#   ./run.sh benchmark   measure FPS and per-stage latency
#   ./run.sh test-telegram  dry-run/live Telegram alert verification
#
# Options are passed through, e.g.:
#   ./run.sh demo --camera --max-frames 600

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
PY="$VENV/bin/python"

if [[ ! -x "$PY" ]]; then
    echo "ERROR: virtualenv not found at $VENV" >&2
    echo "       Run: ./run.sh setup" >&2
    exit 1
fi

# Activate so that any console script this launcher shells out to resolves inside the
# venv. The long-running servers are started with `"$PY" -m …` instead of their console
# scripts: those scripts bake in an absolute interpreter path, so a moved/renamed repo
# silently falls back to a system-wide `uvicorn` running a different Python.
# shellcheck disable=SC1091
source "$VENV/bin/activate"

banner() {
    echo
    echo "=============================================================="
    echo "  FallGuard AI -- $1"
    echo "=============================================================="
}

wait_for_backend() {
    local port="${1:-8000}"
    echo "waiting for the backend on port $port ..."
    for _ in $(seq 1 60); do
        if curl -fsS -m 2 "http://localhost:$port/health" >/dev/null 2>&1; then
            echo "backend is up:  http://localhost:$port"
            echo "API docs:       http://localhost:$port/docs"
            return 0
        fi
        sleep 2
    done
    echo "WARNING: the backend did not become healthy in time." >&2
    echo "         Check its output above for an error." >&2
}

launch_stack() {
    local port="${FALLGUARD_API_PORT:-8000}"
    "$PY" -m uvicorn backend.main:app --host 0.0.0.0 --port "$port" &
    BACKEND_PID=$!
    # Ctrl-C must take down the dashboard too, otherwise it lingers holding port 8501.
    trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT INT TERM
    wait_for_backend "$port"
    echo
    "$PY" -m streamlit run frontend/streamlit_app.py \
        --server.address 0.0.0.0 --server.port 8501 \
        --server.headless true --browser.gatherUsageStats false
}

cmd="${1:-demo}"
shift || true

case "$cmd" in
    setup)
        banner "SETUP"
        "$PY" -m pip install --upgrade pip
        "$PY" -m pip install -r requirements.txt
        "$PY" scripts/download_mediapipe_model.py
        [[ -f .env ]] || { cp .env.example .env; echo "created .env from .env.example"; }
        echo
        echo "Setup complete. Next:  ./run.sh demo"
        ;;

    demo)
        banner "DEMO MODE"
        echo "No camera, no real dataset. Every result is a DEMO output, not an"
        echo "accuracy measurement. See IMPLEMENTATION_STATUS.md."
        echo
        "$PY" scripts/demo.py "$@"
        ;;

    demo-backup)
        banner "DEFENSE DEMO -- REAL CHECKPOINT + RECORDED CLIP"
        # Deterministic fallback for a live defense: the promoted real checkpoint and a
        # recorded CAUCAFall clip instead of a webcam. Telegram settings still come from
        # .env (dry-run stays on unless you set FALLGUARD_TELEGRAM_DRY_RUN=false there).
        export FALLGUARD_MODEL_BACKEND=keras
        export FALLGUARD_MODEL_PATH=models/caucafall_lstm_v2.keras
        export FALLGUARD_MODEL_METADATA_PATH=models/caucafall_lstm_v2.meta.json
        export FALLGUARD_CONFIDENCE_THRESHOLD=0.90
        export FALLGUARD_LOW_LIGHT_ENHANCEMENT=true
        export FALLGUARD_LOW_LIGHT_THRESHOLD=85
        export FALLGUARD_STORE_RAW_VIDEO=false
        export FALLGUARD_ENABLE_MONITOR=true
        export FALLGUARD_CAMERA_SOURCE="${FALLGUARD_DEMO_SOURCE:-data/raw/benchmarks/caucafall_400f.avi}"

        if [[ ! -f "$FALLGUARD_MODEL_PATH" || ! -f "$FALLGUARD_MODEL_METADATA_PATH" ]]; then
            echo "ERROR: promoted checkpoint not found:" >&2
            echo "       $FALLGUARD_MODEL_PATH" >&2
            echo "       $FALLGUARD_MODEL_METADATA_PATH" >&2
            echo "       Build it with: ./run.sh promote --architecture lstm --epochs 60" >&2
            exit 1
        fi
        if [[ ! -f "$FALLGUARD_CAMERA_SOURCE" ]]; then
            echo "ERROR: backup clip not found: $FALLGUARD_CAMERA_SOURCE" >&2
            echo "       Set FALLGUARD_DEMO_SOURCE=/path/to/clip.avi to override." >&2
            exit 1
        fi

        echo "Model:     $FALLGUARD_MODEL_PATH"
        echo "Threshold: $FALLGUARD_CONFIDENCE_THRESHOLD (validation-selected on CAUCAFall)"
        echo "Source:    $FALLGUARD_CAMERA_SOURCE (replayed at native FPS, loops on EOF)"
        echo "Privacy:   FALLGUARD_STORE_RAW_VIDEO=$FALLGUARD_STORE_RAW_VIDEO"
        echo
        echo "The clip is 400 frames; on CPU a full pass takes ~40-60 s (6.8 FPS measured),"
        echo "then the clip loops. First event typically appears 20-35 s in."
        echo "Dashboard: http://localhost:8501"
        echo "API docs:  http://localhost:8000/docs"
        echo "Press Ctrl-C to stop both."
        echo
        launch_stack
        ;;

    test)
        banner "TESTS"
        "$PY" -m pytest "$@"
        ;;

    backend)
        banner "BACKEND"
        echo "API docs: http://localhost:8000/docs"
        exec "$PY" -m uvicorn backend.main:app --host 0.0.0.0 --port "${FALLGUARD_API_PORT:-8000}"
        ;;

    dashboard)
        banner "DASHBOARD"
        echo "Dashboard: http://localhost:8501"
        echo "Make sure the backend is running, otherwise the page shows OFFLINE."
        exec "$PY" -m streamlit run frontend/streamlit_app.py \
            --server.address 0.0.0.0 --server.port 8501 \
            --server.headless true --browser.gatherUsageStats false
        ;;

    both)
        banner "BACKEND + DASHBOARD"
        echo "Dashboard: http://localhost:8501"
        echo "API docs:  http://localhost:8000/docs"
        echo "Press Ctrl-C to stop both."
        echo
        launch_stack
        ;;

    train)
        banner "TRAIN (synthetic)"
        "$PY" scripts/train.py --synthetic "$@"
        ;;

    evaluate)
        banner "EVALUATE"
        "$PY" scripts/evaluate.py "$@"
        ;;

    sample-data)
        banner "GENERATE SYNTHETIC SAMPLE DATA"
        "$PY" scripts/generate_sample_data.py "$@"
        ;;

    extract)
        banner "EXTRACT LANDMARKS"
        "$PY" scripts/extract_landmarks.py "$@"
        ;;

    caucafall-download)
        banner "DOWNLOAD CAUCAFALL v5 (CC BY 4.0)"
        "$PY" scripts/download_caucafall.py "$@"
        ;;

    caucafall)
        banner "INGEST CAUCAFALL"
        "$PY" scripts/prepare_caucafall.py "$@"
        ;;

    caucafall-evaluate)
        banner "EVALUATE CAUCAFALL (per-subject held-out report)"
        "$PY" scripts/evaluate_caucafall.py "$@"
        ;;

    caucafall-cv)
        banner "CAUCAFALL 5-FOLD LEAVE-2-SUBJECTS-OUT CV"
        "$PY" scripts/cv_caucafall.py "$@"
        ;;

    lowlight-ab)
        banner "LOW-LIGHT ENHANCEMENT A/B (0-lux subjects vs well-lit control)"
        "$PY" scripts/ab_low_light.py "$@"
        ;;

    lowlight-parity)
        banner "LOW-LIGHT TRAIN/SERVE PARITY (original vs enhanced landmarks)"
        "$PY" scripts/check_lowlight_parity.py "$@"
        ;;

    promote)
        banner "PROMOTE FINAL REAL CAUCAFALL CHECKPOINT"
        "$PY" scripts/promote_model.py "$@"
        ;;

    urfall-download)
        banner "DOWNLOAD UR FALL DETECTION (external test set)"
        "$PY" scripts/download_urfall.py "$@"
        ;;

    urfall)
        banner "INGEST UR FALL (landmarks only, external test set)"
        "$PY" scripts/prepare_urfall.py "$@"
        ;;

    cross-dataset)
        banner "ZERO-SHOT CROSS-DATASET EVALUATION (CAUCAFall -> UR Fall)"
        "$PY" scripts/evaluate_cross_dataset.py "$@"
        ;;

    tune)
        banner "THRESHOLD SWEEP (validation split only)"
        "$PY" scripts/tune_threshold.py "$@"
        ;;

    compare)
        banner "COMPARE MODELS (LSTM vs BiLSTM)"
        "$PY" scripts/compare_models.py "$@"
        ;;

    benchmark)
        banner "BENCHMARK"
        "$PY" scripts/benchmark.py "$@"
        ;;

    test-telegram)
        banner "TELEGRAM TEST"
        "$PY" scripts/test_telegram.py "$@"
        ;;

    *)
        sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
