"""Simple JSCC training script (template).
- Uses image dataset and trains JSCCModel to reconstruct images through a differentiable channel.
"""
import argparse
import os
from glob import glob
from PIL import Image

import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils

from .model import JSCCModel


class ImageFolderDataset(Dataset):
    def __init__(self, root, transform=None):
        self.files = [p for p in glob(os.path.join(root, "**", "*.jpg"), recursive=True)]
        self.transform = transform or transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.transform(img)


def get_args():
    temp = argparse.ArgumentParser(add_help=False)
    temp.add_argument("--config", type=str, default="", help="Path to YAML config file")
    known, _ = temp.parse_known_args()

    config = {}
    if known.config:
        with open(known.config, 'r') as f:
            config = yaml.safe_load(f) or {}

    parser = argparse.ArgumentParser(description="Train a JSCC encoder-channel-decoder model")
    parser.set_defaults(**config)

    parser.add_argument("--config", type=str, default="", help="Path to YAML config file")
    parser.add_argument("--data-root", type=str, required=True, help="Root folder with training images (*.jpg)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay for optimizer")
    parser.add_argument("--out-dir", type=str, default="outputs/jscc", help="Checkpoint and log directory")
    parser.add_argument("--snr", type=float, default=10.0, help="Fixed SNR in dB for channel during evaluation")
    parser.add_argument("--snr-min", type=float, default=0.0, help="Min SNR for training (for SNR range augmentation)")
    parser.add_argument("--snr-max", type=float, default=20.0, help="Max SNR for training (for SNR range augmentation)")
    parser.add_argument("--latent-dim", type=int, default=128, help="Latent channel dimension")
    parser.add_argument("--image-size", type=int, default=128, help="Training image size (square) to resize to")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint to resume from")
    parser.add_argument("--save-freq", type=int, default=1, help="Save every N epochs")
    parser.add_argument("--lr-scheduler", choices=["step","cosine","none"], default="none")
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--log-dir", type=str, default="", help="TensorBoard log dir")
    parser.add_argument("--log-interval", type=int, default=50, help="Logging interval (batches)")
    return parser.parse_args()


def train(args):
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    import random
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ds = ImageFolderDataset(args.data_root, transform=transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ]))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    model = JSCCModel(in_ch=3, out_ch=3, latent_dim=args.latent_dim, snr_db=args.snr).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.lr_scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    criterion = torch.nn.MSELoss()

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt.get('model_state_dict', ckpt))
        optimizer.load_state_dict(ckpt.get('optimizer_state_dict', {}))

    # during training we can sample SNRs from [snr_min, snr_max] per batch

    writer = SummaryWriter(log_dir=args.log_dir) if args.log_dir else None

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in loader:
            # sample SNR for robustness training
            import random
            snr_val = args.snr if args.snr_min == args.snr_max else random.uniform(args.snr_min, args.snr_max)
            model.channel.snr_db = snr_val

            batch = batch.to(device)
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            step += 1

            if writer and step % args.log_interval == 0:
                writer.add_scalar('train/loss_batch', loss.item(), step)
                writer.add_scalar('train/snr', snr_val, step)

        if scheduler is not None:
            scheduler.step()

        avg_loss = epoch_loss / max(len(loader), 1)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{args.epochs} - loss: {avg_loss:.6f} - lr: {current_lr:.2e}")

        if writer:
            writer.add_scalar('train/loss_epoch', avg_loss, epoch)
            writer.add_scalar('train/lr', current_lr, epoch)
            # log sample input and reconstructions
            try:
                inp = batch[:4].cpu()  # normalized
                recon_vis = recon[:4].detach().cpu()
                # denormalize from normalized (~0.5 mean) to [0,1]
                inp_vis = (inp + 1) / 2 if inp.max() <= 1 else inp
                recon_vis = (recon_vis + 1) / 2 if recon_vis.max() <= 1 else recon_vis
                grid_inp = vutils.make_grid(inp_vis, normalize=True, scale_each=True)
                grid_rec = vutils.make_grid(recon_vis, normalize=True, scale_each=True)
                writer.add_image('train/input', grid_inp, epoch)
                writer.add_image('train/recon', grid_rec, epoch)
            except Exception:
                pass

        if epoch % args.save_freq == 0:
            ckpt_path = os.path.join(args.out_dir, f"jscc_epoch{epoch}.pth")
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    args = get_args()
    train(args)
