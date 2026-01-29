"""Simulation runner (template).
- Loads a JSCC model and runs a simple end-to-end transmission simulation over a specified channel.
- Intended as a starting point to plug in CARLA / SUMO generated frames and multi-vehicle logic.
"""
import argparse
import os
import torch
from PIL import Image
from torchvision import transforms

from jscc.model import JSCCModel
from sim.channel import add_awgn, packet_drop, rayleigh_fading
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils


def get_args():
    temp = argparse.ArgumentParser(add_help=False)
    temp.add_argument("--config", type=str, default="", help="Path to YAML config file")
    known, _ = temp.parse_known_args()

    config = {}
    if known.config and os.path.exists(known.config):
        import yaml
        with open(known.config, 'r') as f:
            config = yaml.safe_load(f) or {}

    parser = argparse.ArgumentParser(description="Run a simple JSCC transmission simulation on a single image")
    parser.set_defaults(**config)

    parser.add_argument("--config", type=str, default="", help="Path to YAML config file")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--image", type=str, required=True, help="Input image file to simulate transmission")
    parser.add_argument("--snr", type=float, default=10.0, help="SNR in dB used for AWGN channel")
    parser.add_argument("--channel", choices=['awgn','packet_drop','rayleigh'], default='awgn', help="Channel model to simulate")
    parser.add_argument("--drop-prob", type=float, default=0.0, help="Packet drop probability for packet_drop channel")
    parser.add_argument("--out-dir", type=str, default='outputs/sim', help="Output directory for reconstructions")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--visualize", action='store_true', help="Save side-by-side comparison image")
    parser.add_argument("--log-dir", type=str, default="", help="TensorBoard log dir to record sample inputs/reconstructions")
    return parser.parse_args()


def main(args):
    device = torch.device(args.device)
    model = JSCCModel(snr_db=args.snr)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img = Image.open(args.image).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    writer = SummaryWriter(log_dir=args.log_dir) if args.log_dir else None

    with torch.no_grad():
        # encode
        z = model.encoder(x)
        # apply selected channel
        if args.channel == 'awgn':
            z_noisy = add_awgn(z, args.snr)
        elif args.channel == 'packet_drop':
            z_noisy = packet_drop(z, drop_prob=args.drop_prob)
        else:
            z_noisy = rayleigh_fading(z)
        x_hat = model.decoder(z_noisy)

    out_path = os.path.join(args.out_dir, os.path.splitext(os.path.basename(args.image))[0] + f"_recon_snr{args.snr}.png")
    os.makedirs(args.out_dir, exist_ok=True)
    # denormalize
    recon = (x_hat.squeeze(0).cpu().clamp(-1, 1) + 1) / 2
    transforms.ToPILImage()(recon).save(out_path)
    print(f"Saved reconstruction to {out_path}")

    # optionally log images to tensorboard
    if writer:
        try:
            inp_vis = (x.squeeze(0).cpu() + 1) / 2 if x.max() <= 1 else x.squeeze(0).cpu()
            recon_vis = recon
            grid_inp = vutils.make_grid(inp_vis.unsqueeze(0), normalize=True, scale_each=True)
            grid_rec = vutils.make_grid(recon_vis.unsqueeze(0), normalize=True, scale_each=True)
            writer.add_image('sim/input', grid_inp, 0)
            writer.add_image('sim/recon', grid_rec, 0)
        except Exception:
            pass

    if args.visualize:
        # create side-by-side image
        from PIL import ImageOps
        in_pil = Image.open(args.image).convert('RGB').resize((recon.shape[1], recon.shape[0]))
        rec_pil = transforms.ToPILImage()(recon)
        combined = Image.new('RGB', (in_pil.width + rec_pil.width, in_pil.height))
        combined.paste(in_pil, (0, 0))
        combined.paste(rec_pil, (in_pil.width, 0))
        vis_path = os.path.join(args.out_dir, os.path.splitext(os.path.basename(args.image))[0] + f"_vis_snr{args.snr}.png")
        combined.save(vis_path)
        print(f"Saved visualization to {vis_path}")


if __name__ == "__main__":
    args = get_args()
    main(args)
