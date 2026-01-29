"""Evaluation utilities (template).
Contains simple utilities to compute communication and detection related metrics.
"""
import numpy as np
import torch


def psnr(x, y, max_val=1.0):
    mse = ((x - y) ** 2).mean().item()
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val / np.sqrt(mse))


def iou(box_a, box_b):
    # boxes in [x1,y1,x2,y2]
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    xi1 = max(xa1, xb1)
    yi1 = max(ya1, yb1)
    xi2 = min(xa2, xb2)
    yi2 = min(ya2, yb2)
    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter = inter_w * inter_h
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter
    if union == 0:
        return 0.0
    return inter / union


def simple_map(pred_boxes, gt_boxes, iou_thresh=0.5):
    # Very simple mAP-like metric: precision at fixed IoU threshold
    # pred_boxes, gt_boxes: lists of boxes per image
    precisions = []
    for p, g in zip(pred_boxes, gt_boxes):
        matched = 0
        used = set()
        for pb in p:
            for i, gb in enumerate(g):
                if i in used:
                    continue
                if iou(pb, gb) >= iou_thresh:
                    matched += 1
                    used.add(i)
                    break
        prec = matched / max(len(p), 1)
        precisions.append(prec)
    return float(np.mean(precisions))
