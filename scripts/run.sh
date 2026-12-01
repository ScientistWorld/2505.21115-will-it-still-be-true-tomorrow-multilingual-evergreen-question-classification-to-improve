#!/bin/bash
# Default job: reproduce the gym's reference end to end (majority baseline,
# EG-E5 large = stored reference, EG-E5 small, all scorers, validate.py).
# The hardening sweep that chose the reference seeds and measured the variants and
# shortcuts is redteam/hardening/run_hardening.sh (resumable; see HARDENING.md).
set -e
cd /home/user
bash scripts/reproduce.sh
