"""Simple detection training script (template).
- Replace `CustomDetectionDataset` with your dataset implementation.
- Uses `torchvision` Faster R-CNN as a starting point.
"""
import argparse
import os
try:
    import yaml
except Exception:
    yaml = None
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils


def collate_fn(batch):
    return tuple(zip(*batch))


# Legacy placeholder dataset replaced by implementations in `detection/dataset.py`.
# See: detection/dataset.py with `build_dataset(kind, root, ...)` factory and `collate_fn`.

try:
    from .dataset import build_dataset, collate_fn as dataset_collate_fn
except Exception:
    build_dataset = None
    dataset_collate_fn = None

# keep a local alias for backward compatibility
CustomDetectionDataset = None



def get_args():
    # Allow providing a config file that sets defaults, but allow CLI to override.
    # First parse --config if provided to pre-load defaults.
    temp = argparse.ArgumentParser(add_help=False)
    temp.add_argument("--config", type=str, default="", help="Path to YAML config file")
    known, _ = temp.parse_known_args()

    config = {}
    if known.config:
        import yaml
        with open(known.config, 'r') as f:
            config = yaml.safe_load(f) or {}

    parser = argparse.ArgumentParser(description="Train a detection model (Faster-RCNN template)")
    parser.set_defaults(**config)

    parser.add_argument("--config", type=str, default="", help="Path to YAML config file")
    parser.add_argument("--data-root", type=str, required=True, help="Path to dataset root (e.g., KITTI/COCO formatted)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per iteration")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for optimizer")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of classes including background")
    parser.add_argument("--out-dir", type=str, default="outputs/detection", help="Directory to save checkpoints and logs")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda or cpu)")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of DataLoader workers")
    parser.add_argument("--image-size", type=int, default=800, help="Short side resize for images")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume training")
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained backbone weights")
    parser.add_argument("--save-freq", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument("--lr-scheduler", choices=["step", "cosine", "none"], default="none", help="LR scheduler type")
    parser.add_argument("--step-size", type=int, default=5, help="StepLR step size")
    parser.add_argument("--gamma", type=float, default=0.1, help="StepLR gamma")
    parser.add_argument("--log-dir", type=str, default="", help="TensorBoard log directory")
    parser.add_argument("--log-interval", type=int, default=20, help="Iterations between logging scalars")
    return parser.parse_args()


def train(args):
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    import random
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = fasterrcnn_resnet50_fpn(pretrained=args.pretrained, num_classes=args.num_classes)
    model.to(device)

    # build dataset
    if build_dataset is None:
        raise RuntimeError('Dataset factory not available. Ensure detection/dataset.py exists and is importable.')

    # dataset kind: use 'synthetic' by default if the data root contains annotations.json
    dataset_kind = 'synthetic' if os.path.exists(os.path.join(args.data_root, 'annotations.json')) else 'kitti'
    if hasattr(args, 'dataset_kind') and args.dataset_kind:
        dataset_kind = args.dataset_kind

    if dataset_kind == 'synthetic':
        import json
        with open(os.path.join(args.data_root, 'annotations.json'), 'r') as f:
            ann = json.load(f)
        dataset = build_dataset('synthetic', args.data_root, annotations=ann, transform=None)
    elif dataset_kind == 'kitti':
        dataset = build_dataset('kitti', args.data_root, transform=None)
    else:
        raise ValueError(f'Unsupported dataset kind: {dataset_kind}')

    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset_collate_fn or collate_fn, num_workers=args.num_workers)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.lr_scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    writer = SummaryWriter(log_dir=args.log_dir) if args.log_dir else None

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt.get('model_state_dict', ckpt))
        optimizer.load_state_dict(ckpt.get('optimizer_state_dict', {}))
        start_epoch = ckpt.get('epoch', 1) + 1

    step = 0
    # simple validation: run one pass on dataset and compute simple mAP-like precision (IOU based)
    from eval.eval import simple_map

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        all_preds = []
        all_gts = []
        for images, targets in data_loader:
            images = list(img.to(device) for img in images)
            # targets should already be dicts with tensors
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            step += 1

            if writer and step % args.log_interval == 0:
                for k, v in loss_dict.items():
                    writer.add_scalar(f"loss/{k}", v.item(), step)
                writer.add_scalar("loss/total", losses.item(), step)

        if 'scheduler' in locals() and scheduler is not None:
            scheduler.step()

        avg_loss = epoch_loss / max(len(data_loader), 1)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{args.epochs} - avg_loss: {avg_loss:.4f} - lr: {current_lr:.2e}")

        # Validation pass (fast): run model in eval on a subset
        model.eval()
        # use small subset (up to 20 images) for quick validation
        n_val = min(20, len(dataset))
        val_loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=dataset_collate_fn or collate_fn)
        preds = []
        gts = []
        with torch.no_grad():
            for i, (img, t) in enumerate(val_loader):
                if i >= n_val:
                    break
                img = list(iv.to(device) for iv in img)
                out = model(img)
                # out is a list of dicts (boxes, labels, scores)
                boxes = out[0].get('boxes', torch.zeros((0,4))).cpu().numpy().tolist()
                preds.append(boxes)
                gt_boxes = t[0]['boxes'].cpu().numpy().tolist() if t and t[0]['boxes'].numel() else []
                gts.append(gt_boxes)
        val_prec = simple_map(preds, gts)
        print(f"Validation precision (subset {n_val}): {val_prec:.4f}")
        if writer:
            writer.add_scalar('val/precision', val_prec, epoch)

        if writer:
            writer.add_scalar('train/avg_loss', avg_loss, epoch)
            writer.add_scalar('train/lr', current_lr, epoch)
            # log a sample batch as image grid if possible
            try:
                first_images = images if isinstance(images, list) else [images]
                if isinstance(first_images[0], torch.Tensor):
                    grid = vutils.make_grid([img.cpu() for img in first_images[:4]], normalize=True, scale_each=True)
                    writer.add_image('train/sample_images', grid, epoch)
            except Exception:
                pass

        ckpt_path = os.path.join(args.out_dir, f"detection_epoch{epoch}.pth")
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    args = get_args()
    train(args)
