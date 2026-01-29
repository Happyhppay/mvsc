"""Create a small synthetic COCO-style detection dataset for smoke testing.
Generates images with random rectangles and writes a minimal COCO annotations JSON.
"""
import json
import os
import random
from PIL import Image, ImageDraw


def create_synthetic(output_root, num_images=20, img_size=(320, 240), max_boxes=5):
    os.makedirs(output_root, exist_ok=True)
    images_dir = os.path.join(output_root, 'images')
    os.makedirs(images_dir, exist_ok=True)
    ann = {'images': [], 'annotations': [], 'categories': [{'id':1,'name':'object'}]}

    ann_id = 1
    for i in range(num_images):
        fname = f'image_{i:04d}.jpg'
        w, h = img_size
        im = Image.new('RGB', (w, h), (random.randint(0,255), random.randint(0,255), random.randint(0,255)))
        draw = ImageDraw.Draw(im)
        num_boxes = random.randint(1, max_boxes)
        anns = []
        for _ in range(num_boxes):
            bw = random.randint(20, w//3)
            bh = random.randint(20, h//3)
            x0 = random.randint(0, w - bw)
            y0 = random.randint(0, h - bh)
            x1 = x0 + bw
            y1 = y0 + bh
            draw.rectangle([x0,y0,x1,y1], outline=(255,255,255), width=2)
            ann['annotations'].append({'id': ann_id, 'image_id': i, 'category_id': 1, 'bbox': [x0, y0, bw, bh]})
            ann_id += 1
        im.save(os.path.join(images_dir, fname), quality=90)
        ann['images'].append({'id': i, 'file_name': fname, 'width': w, 'height': h})

    with open(os.path.join(output_root, 'annotations.json'), 'w') as f:
        json.dump(ann, f)
    print(f'Created synthetic dataset at {output_root}')


if __name__ == '__main__':
    create_synthetic('data/synthetic_coco_small', num_images=40)
