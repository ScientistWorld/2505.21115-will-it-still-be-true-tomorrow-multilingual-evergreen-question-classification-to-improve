#!/bin/bash
# Hardening job (1 GPU): retrains the reference recipe at the paper's settings
# over 5 seeds plus E5-small, better/weaker variants and a shortcut check, then
# runs every scenario through the gym's scorers. See redteam/hardening/.
set -e
cd /home/user
bash redteam/hardening/run_hardening.sh
