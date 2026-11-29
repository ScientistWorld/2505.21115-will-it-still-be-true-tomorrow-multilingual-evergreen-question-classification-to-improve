#!/bin/bash
# Hardening job (1 GPU): retrains the reference recipe at the paper's settings
# over 5 seeds plus E5-small over 3 seeds, better/weaker variants and a shortcut
# check on the new evaluation format (opaque per-row ids), runs every scenario
# through the gym's scorers, then installs the median-seed reference runs and
# regenerates scoring/scores*.json. See redteam/hardening/.
set -e
cd /home/user
bash redteam/hardening/run_hardening.sh
