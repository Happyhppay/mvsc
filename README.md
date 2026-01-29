# Multi-vehicle Semantic Communication

Minimal project skeleton for the multi-vehicle semantic communication project.

Quick start

1. Create a Python virtual environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Fill dataset paths and run detection or jscc training examples:

```bash
python detection\train.py --data-root /path/to/dataset --epochs 10
python jscc\train.py --data-root /path/to/images --epochs 50
```

Project layout

- `detection/` - detection model and training script
- `jscc/` - JSCC model and training script
- `sim/` - simulation utilities (CARLA, SUMO integration placeholders)

See individual scripts for CLI options and customization.

## Logging & configs ✅
- Most scripts accept a `--config /path/to/config.yaml` to load defaults (examples in `configs/`).
- Use `--log-dir outputs/tb/<run>` to enable TensorBoard logging; start visualizer with:

```bash
tensorboard --logdir outputs/tb
```

- Example configs are provided in `configs/` for quick experiments.