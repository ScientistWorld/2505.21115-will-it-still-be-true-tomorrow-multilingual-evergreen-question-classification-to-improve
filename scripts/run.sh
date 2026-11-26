#!/bin/bash
# TEMPORARY (redteam audit): run every redteam run, then the summary.
# Restored to the gym's version with git after the audit.
set -e
cd /home/user
bash redteam/run_all.sh all
