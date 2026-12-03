#!/bin/bash
# Start the Whisper transcription server (dictate-server.py) with the venv's
# CUDA libraries on the library path. Used by systemd/dictation-server.service.
# Arguments are passed through, e.g. --port 8765 --model medium.en

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source venv/bin/activate

# cuDNN/cuBLAS from pip wheels, as in start-dictation-daemon.sh
PYTHON_VERSION=$(python3 -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
CUDNN_PATH="$SCRIPT_DIR/venv/lib/$PYTHON_VERSION/site-packages/nvidia/cudnn/lib"
CUBLAS_PATH="$SCRIPT_DIR/venv/lib/$PYTHON_VERSION/site-packages/nvidia/cublas/lib"
if [ -d "$CUDNN_PATH" ]; then
	export LD_LIBRARY_PATH="$CUDNN_PATH:$CUBLAS_PATH:${LD_LIBRARY_PATH:-}"
fi

exec python3 dictate-server.py "$@"
