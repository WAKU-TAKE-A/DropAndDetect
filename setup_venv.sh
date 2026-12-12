#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt
echo "Setup complete. For ONNX export, also run:"
echo "  ./venv/bin/python -m pip install -r requirements-export.txt"
