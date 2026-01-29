"""Dataset utilities: COCO, KITTI adapters and a generic factory.
Includes a small COCO-style loader using pycocotools or a lightweight parser if pycocotools not available.
Also defines a simple collate function used in training.
"""
import os
from typing import List
import torch
from PIL import Image
import torchvision.transforms as T


def collate_fn(batch):
    return tuple(zip(*batch))


class SyntheticCOCODataset(torch.utils.data.Dataset):
    """Simple COCO-style synthetic dataset for quick smoke tests.
    Expects images in `images/` and a COCO-format annotations dict passed in or read from JSON.
    """

    def __init__(self, images_dir, annotations, transform=None):
        self.images_dir = images_dir
        self.annotations = annotations
        self.transform = transform or T.Compose([
            T.ToTensor(),
        ])
        self.imgs = {img['id']: img for img in self.annotations['images']}
        # group annotations by image
        self.ann_map = {}
        for a in self.annotations['annotations']:
            self.ann_map.setdefault(a['image_id'], []).append(a)
        self.ids = list(self.imgs.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_meta = self.imgs[self.ids[idx]]
        img_path = os.path.join(self.images_dir, img_meta['file_name'])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        anns = self.ann_map.get(img_meta['id'], [])
        boxes = []
        labels = []
        for a in anns:
            x, y, w, h = a['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(a.get('category_id', 1))

        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        }
        return img, target


class KITTILabelDataset(torch.utils.data.Dataset):
    """A minimal KITTI detection dataset adapter.
    Expects folder structure with images/ and labels/ where each label file has one line per object:
      <class> <truncated> <occluded> <alpha> <bbox_left> <bbox_top> <bbox_right> <bbox_bottom> ...
    This parser only extracts bbox and uses a naive class mapping.
    """

    CLASS_MAP = {
        'Car': 1,
        'Pedestrian': 2,
        'Cyclist': 3
    }

    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform or T.Compose([T.ToTensor()])
        self.images_dir = os.path.join(root, 'images')
        self.labels_dir = os.path.join(root, 'labels')
        self.files = sorted([f for f in os.listdir(self.images_dir) if f.lower().endswith(('.png', '.jpg'))])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(self.labels_dir, label_name)

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        boxes = []
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 8:
                        continue
                    cls = parts[0]
                    try:
                        cls_id = self.CLASS_MAP.get(cls, 1)
                        left, top, right, bottom = map(float, parts[4:8])
                        boxes.append([left, top, right, bottom])
                        labels.append(cls_id)
                    except Exception:
                        continue

        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        }
        return img, target


def build_dataset(kind: str, root: str, **kwargs):
    """Factory: kind in ['coco', 'kitti', 'synthetic']"""
    kind = kind.lower()
    if kind == 'kitti':
        return KITTILabelDataset(root, transform=kwargs.get('transform'))
    elif kind == 'synthetic':
        ann = kwargs.get('annotations')
        images_dir = kwargs.get('images_dir', root)
        return SyntheticCOCODataset(images_dir, ann, transform=kwargs.get('transform'))
    elif kind == 'coco':
        # try to use pycocotools but don't require it for synthetic usage
        try:
            from pycocotools.coco import COCO
        except Exception:
            raise RuntimeError('pycocotools is required for COCO dataset support; install pycocotools')
        annfile = kwargs.get('annfile')
        if annfile is None:
            raise ValueError('annfile must be provided for coco dataset')
        coco = COCO(annfile)

        class COCOAdapter(torch.utils.data.Dataset):
            def __init__(self, coco, transform=None):
                self.coco = coco
                self.ids = list(coco.imgs.keys())
                self.transform = transform

            def __len__(self):
                return len(self.ids)

            def __getitem__(self, idx):
                img_id = self.ids[idx]
                img_meta = self.coco.loadImgs(img_id)[0]
                path = os.path.join(os.path.dirname(annfile), img_meta['file_name'])
                img = Image.open(path).convert('RGB')
                if self.transform:
                    img = self.transform(img)

                ann_ids = self.coco.getAnnIds(imgIds=img_id)
                anns = self.coco.loadAnns(ann_ids)
                boxes = []
                labels = []
                for a in anns:
                    x, y, w, h = a['bbox']
                    boxes.append([x, y, x+w, y+h])
                    labels.append(a['category_id'])
                target = {
                    'boxes': torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0,4),dtype=torch.float32),
                    'labels': torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,),dtype=torch.int64)
                }
                return img, target

        return COCOAdapter(coco, transform=kwargs.get('transform'))
    else:
        raise ValueError(f'Unknown dataset kind: {kind}')
