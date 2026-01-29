# Detection Module

Purpose: Training and evaluation scripts for object detection used as the local perception component.

Quick start

- Train:
  ```bash
  python detection/train.py --data-root /path/to/dataset --epochs 20 --batch-size 4 --lr 1e-4 --out-dir outputs/detection
  ```

Key CLI options

- `--data-root`: Dataset root path (KITTI/COCO-style annotations)
- `--epochs`, `--batch-size`, `--lr`, `--weight-decay`
- `--num-classes`: number of classes including background
- `--pretrained`: use a pretrained backbone
- `--resume`: checkpoint to resume training from
- `--lr-scheduler`: one of `step`, `cosine`, `none` (use `--step-size`, `--gamma` for step)

Notes

- Implement `CustomDetectionDataset` to return `(image, target)` where `target` is a dict with `boxes` and `labels`.