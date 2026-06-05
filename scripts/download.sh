#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 1.6 GB
# Estimated disk usage after extraction/cache metadata: 5.4 GB
#
# This script writes to workspace-local paths so a future user with just this
# repository can fetch everything needed before submitting compute jobs.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/multilingual-e5-large-instruct ]; then
  uvx --from huggingface-hub hf download \
    intfloat/multilingual-e5-large-instruct \
    --local-dir data/downloads/multilingual-e5-large-instruct
fi

if [ ! -e data/downloads/multilingual-e5-small ]; then
  uvx --from huggingface-hub hf download \
    intfloat/multilingual-e5-small \
    --local-dir data/downloads/multilingual-e5-small
fi
