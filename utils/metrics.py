"""Utility metrics: PSNR, SSIM (placeholder), simple communication metrics."""
import torch
import numpy as np


def psnr_tensor(x, y, max_val=1.0):
    mse = torch.mean((x - y) ** 2).item()
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val / np.sqrt(mse))


def bit_rate(bits_per_frame, frame_rate=10.0):
    # bits per second
    return bits_per_frame * frame_rate
