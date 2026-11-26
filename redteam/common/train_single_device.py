#!/usr/bin/env python3
"""Run method/train_ege5.py on exactly one device.

When a job exposes more than one GPU, the HF Trainer silently wraps the model in
DataParallel and multiplies the effective batch size by the GPU count. The
reference was trained on one GPU (batch 16), so redteam reruns cap the visible
device count at 1 here instead of touching CUDA_VISIBLE_DEVICES.
"""
import runpy
import sys

import torch

real = torch.cuda.device_count()
torch.cuda.device_count = lambda: min(real, 1)
print(f"[redteam] visible CUDA devices: {real}; training on {torch.cuda.device_count()}", flush=True)
sys.argv = ["/home/user/method/train_ege5.py", *sys.argv[1:]]
runpy.run_path("/home/user/method/train_ege5.py", run_name="__main__")
