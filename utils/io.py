"""IO utilities: checkpoint save/load and small helpers."""
import os
import torch


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, map_location=None):
    return torch.load(path, map_location=map_location)
