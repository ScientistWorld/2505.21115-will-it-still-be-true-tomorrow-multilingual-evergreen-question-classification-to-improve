#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  torch --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
  transformers==4.52.4 \
  datasets==3.6.0 \
  accelerate==1.7.0 \
  pandas==2.2.3 \
  numpy==2.2.6 \
  scikit-learn==1.6.1 \
  pyyaml==6.0.2 \
  safetensors==0.5.3 \
  sentencepiece==0.2.0
