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

port_in_use() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

require_free_port() {
    local port="$1"
    if port_in_use "$port"; then
        echo "ERROR: port $port is already in use, so the demo cannot start cleanly." >&2
        echo "       Stop the old process (Ctrl-C in its terminal), or inspect it with:" >&2
        echo "         ss -ltnp | grep ':$port'" >&2
        exit 1
    fi
}

wait_for_dashboard() {
    local port="${1:-8501}"
    for _ in $(seq 1 90); do
        if curl -fsS -m 2 "http://localhost:$port/_stcore/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

open_browser_when_ready() {
    [[ "${FALLGUARD_DEMO_NO_BROWSER:-0}" == "1" ]] && return 0
    [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || return 0
    command -v xdg-open >/dev/null 2>&1 || return 0
    wait_for_dashboard 8501 || return 0
    xdg-open "http://localhost:8501" >/dev/null 2>&1 || true
}

stop_stack() {
    local pid
    for pid in "${BACKEND_PID:-}" "${DASHBOARD_PID:-}" "${BROWSER_PID:-}"; do
        [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done
    # Ctrl-C normally reaches the whole process group, but `timeout`/IDE stop buttons only
    # signal this script. Give uvicorn a moment, then guarantee the ports are free.
    for _ in $(seq 1 10); do
        kill -0 "${BACKEND_PID:-0}" 2>/dev/null || break
        sleep 0.3
    done
    for pid in "${BACKEND_PID:-}" "${DASHBOARD_PID:-}" "${BROWSER_PID:-}"; do
        [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null || true
    done
}

launch_stack() {
    local port="${FALLGUARD_API_PORT:-8000}"
    local dashboard_port=8501

    require_free_port "$port"
    require_free_port "$dashboard_port"

    # --no-access-log keeps the console readable: the dashboard polls every second.
    "$PY" -m uvicorn backend.main:app --host 0.0.0.0 --port "$port" --no-access-log &
    BACKEND_PID=$!
    BROWSER_PID=""
    DASHBOARD_PID=""
    # Ctrl-C must take down the dashboard too, otherwise it lingers holding port 8501.
    trap 'stop_stack' EXIT INT TERM
    wait_for_backend "$port"

    # The dashboard reads this so a non-default API port still works.
    export FALLGUARD_API_URL="${FALLGUARD_API_URL:-http://localhost:$port}"
    open_browser_when_ready &
    BROWSER_PID=$!
    echo
    # fileWatcherType=none avoids re-runs when the demo writes its SQLite file;
    # toolbarMode=minimal hides Streamlit's developer chrome during a defense.
    "$PY" -m streamlit run frontend/streamlit_app.py \
        --server.address 0.0.0.0 --server.port "$dashboard_port" \
        --server.headless true --browser.gatherUsageStats false \
        --server.fileWatcherType none --client.toolbarMode minimal &
    DASHBOARD_PID=$!
    # Waiting on the background dashboard lets the trap run immediately on Ctrl-C instead
    # of after the foreground Streamlit process decides to exit.
    wait "$DASHBOARD_PID"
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
        pose_asset="${FALLGUARD_POSE_MODEL_PATH:-ai/pose/mediapipe_models/pose_landmarker_lite.task}"
        if [[ ! -f "$pose_asset" ]]; then
            echo "ERROR: MediaPipe pose asset missing: $pose_asset" >&2
            echo "       Run: ./run.sh setup" >&2
            exit 1
        fi

        # Fail before touching anything: a second instance must not reset the demo database
        # that the already-running instance is using.
        require_free_port "${FALLGUARD_API_PORT:-8000}"
        require_free_port 8501

        # A clean, predictable store for the demo. Kept separate from data/fallguard.db so a
        # rehearsal never leaves test events in the real database. Set FALLGUARD_DEMO_DB to
        # keep events across restarts.
        if [[ -z "${FALLGUARD_DEMO_DB:-}" ]]; then
            export FALLGUARD_DB_PATH="data/demo.db"
            rm -f data/demo.db data/demo.db-wal data/demo.db-shm
            events_note="fresh (data/demo.db)"
        else
            export FALLGUARD_DB_PATH="$FALLGUARD_DEMO_DB"
            events_note="$FALLGUARD_DEMO_DB (kept)"
        fi

        tg_mode="$("$PY" -c 'from ai.config import get_settings; s = get_settings(); print("LIVE (dry_run=false)" if (s.telegram_configured and not s.telegram_dry_run) else "dry-run (no network send)")' 2>/dev/null || echo "unknown")"

        echo "Model:     $FALLGUARD_MODEL_PATH"
        echo "Threshold: $FALLGUARD_CONFIDENCE_THRESHOLD (validation-selected on CAUCAFall)"
        echo "Source:    $FALLGUARD_CAMERA_SOURCE (replayed at native FPS, loops on EOF)"
        echo "Events:    $events_note"
        echo "Telegram:  $tg_mode"
        echo "Privacy:   FALLGUARD_STORE_RAW_VIDEO=$FALLGUARD_STORE_RAW_VIDEO"
        echo
        echo "The clip is 400 frames; on CPU a full pass takes ~40-60 s (6.8 FPS measured),"
        echo "then the clip loops. First event typically appears 20-35 s in."
        echo
        echo "The dashboard opens automatically when it is ready (disable: FALLGUARD_DEMO_NO_BROWSER=1)."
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
