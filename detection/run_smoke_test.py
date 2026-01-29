"""Smoke test: create a small synthetic dataset and run a short training+validation loop to verify end-to-end flow."""
import os
import tempfile
import shutil

from detection.create_synthetic_dataset import create_synthetic
from detection.train import get_args, train
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-dir', type=str, default='', help='Optional work dir; default uses temp dir')
    parser.add_argument('--epochs', type=int, default=2)
    args = parser.parse_args()

    tmp = args.work_dir or tempfile.mkdtemp(prefix='smoke_')
    print('Using work dir:', tmp)
    create_synthetic(tmp, num_images=40)

    # build args for train
    cfg = {
        'config': '',
        'data_root': tmp,
        'epochs': args.epochs,
        'batch_size': 4,
        'lr': 1e-4,
        'out_dir': os.path.join(tmp, 'outputs'),
        'device': 'cpu',
        'log_dir': '',
        'resume': '',
        'pretrained': False
    }

    # call train by constructing a simple namespace
    class A: pass
    a = A()
    for k, v in cfg.items():
        setattr(a, k, v)

    try:
        train(a)
        print('Smoke test training finished')
    finally:
        if not args.work_dir:
            print('Cleaning temporary dir')
            shutil.rmtree(tmp)


if __name__ == '__main__':
    main()
