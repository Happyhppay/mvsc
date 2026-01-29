# Simulation Module

Purpose: Simple simulation utilities to emulate channels and run transmission experiments.

Quick start

- Run a single-image simulation:
  ```bash
  python sim/run_sim.py --model outputs/jscc/jscc_epoch50.pth --image examples/scene.jpg --channel awgn --snr 10
  ```

Key CLI options

- `--channel`: choose between `awgn`, `packet_drop`, `rayleigh`
- `--drop-prob`: packet drop probability for `packet_drop` channel
- `--out-dir`: where reconstructed images are saved

Notes

- CARLA/SUMO integration is left as placeholders in this template; extend `sim/run_sim.py` to load multiple frames and multi-agent flows.