# JSCC Module

Purpose: End-to-end joint source-channel coding model and training scripts for semantic compression.

Quick start

- Train:
  ```bash
  python jscc/train.py --data-root /path/to/images --epochs 50 --batch-size 16 --lr 1e-3 --out-dir outputs/jscc
  ```

Key CLI options

- `--snr`: SNR used for evaluation
- `--snr-min` / `--snr-max`: range of SNR used during training for robustness
- `--latent-dim`: channel latent dimension
- `--image-size`: resize images to this square size during training
- `--resume`, `--save-freq`, `--lr-scheduler`

Notes

- The template `JSCCModel` uses an `AWGNChannel` layer; you can extend it to support more realistic channels.
- Use `sim/run_sim.py` to run single-image transmission experiments (supports AWGN, packet drop, Rayleigh).