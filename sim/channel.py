"""Simple channel simulation utilities: AWGN, packet drop, simple Rayleigh placeholder."""
import torch


def add_awgn(x, snr_db):
    snr_linear = 10 ** (snr_db / 10.0)
    power = x.pow(2).mean()
    noise_var = power / snr_linear
    noise = x.new_empty(x.size()).normal_(0, noise_var.sqrt())
    return x + noise


def packet_drop(x, drop_prob=0.1):
    mask = (torch.rand(x.size(0)) > drop_prob).float().to(x.device)
    return x * mask.view(-1, *([1] * (x.dim() - 1)))


def rayleigh_fading(x):
    # Placeholder: apply random multiplicative fading per-channel
    fading = torch.randn(x.size(0), x.size(1), 1, 1).to(x.device).abs()
    return x * fading
