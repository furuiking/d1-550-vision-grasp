"""Depth preprocessing and camera-frame pinhole projection, independent of ROS."""
import cv2
import numpy as np


def crop_origin(shape, size, offset):
    h, w = shape
    x, y = (w - size) // 2, (h - size) // 2 - offset
    if size <= 0 or min(x, y) < 0 or x + size > w or y + size > h:
        raise ValueError("crop outside depth image")
    return x, y


def process_depth_image(depth, crop_size, out_size=300, return_mask=False, crop_y_offset=0):
    x, y = crop_origin(depth.shape, crop_size, crop_y_offset)
    region = depth[y:y + crop_size, x:x + crop_size].astype(np.float32, copy=True)
    with np.errstate(invalid="ignore"):
        invalid = ~np.isfinite(region) | (region <= 0)
    if invalid.all():
        raise ValueError("no positive, finite depths")
    if invalid.any():
        # Fill for CNN context only. Never select a filled pixel as a target.
        region[invalid] = 0
        region = cv2.inpaint(np.pad(region, 1, mode="reflect"),
                             np.pad(invalid.astype(np.uint8), 1, mode="reflect"),
                             1, cv2.INPAINT_NS)[1:-1, 1:-1]
    if out_size != crop_size:
        dims = (out_size, out_size)
        region = cv2.resize(region, dims, interpolation=cv2.INTER_AREA)
        invalid = cv2.resize(invalid.astype(np.float32), dims,
                             interpolation=cv2.INTER_AREA) > 0
    return (region, invalid) if return_mask else region


def best_grasp(depth, invalid, score, width_px, intrinsics, image_shape,
               crop_size, y_offset, min_depth, max_depth, min_width, center_block=False):
    """Return X, Y, Z, jaw width (metres) and quality. The pose stays in optical axes."""
    if not (depth.shape == invalid.shape == score.shape == width_px.shape):
        raise ValueError("prediction and depth shapes differ")
    k = np.asarray(intrinsics, dtype=float).reshape(3, 3)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    if not np.isfinite(k).all() or min(fx, fy) <= 0:
        raise ValueError("invalid camera intrinsics")
    x0, y0 = crop_origin(image_shape, crop_size, y_offset)
    sx, sy = crop_size / depth.shape[1], crop_size / depth.shape[0]
    with np.errstate(invalid="ignore"):
        width = width_px * (sx / fx) * depth
        valid = (~np.asarray(invalid, dtype=bool) & np.isfinite(depth) &
                 np.isfinite(score) & np.isfinite(width) & (score > 0) & (score <= 1) &
                 (depth >= min_depth) & (depth <= max_depth) & (width >= min_width))
    if not valid.any():
        raise ValueError("no valid grasp candidate")
    row, col = np.unravel_index(np.argmax(np.where(valid, score, -np.inf)), depth.shape)
    if center_block:
        # The demo has a single flat-topped block. A peak near its edge is unstable.
        surface = (~np.asarray(invalid, dtype=bool) &
                   (np.abs(depth - depth[row, col]) <= 0.006)).astype(np.uint8)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(surface)
        label = labels[row, col]
        x, y, w, h, area = stats[label]
        if (area < 25 or min(x, y) == 0 or x + w >= depth.shape[1] or y + h >= depth.shape[0]):
            raise ValueError("expected an isolated flat block within the frame")
        u, v = np.rint(centers[label]).astype(int)
        if labels[v, u] != label or not valid[v, u]:
            raise ValueError("invalid block centre")
        row, col = v, u
    # Only deproject the winning pixel. Map resized pixel centres back to the ROI.
    z = float(depth[row, col])
    u = x0 + (col + 0.5) * sx - 0.5
    v = y0 + (row + 0.5) * sy - 0.5
    return (float((u - cx) * z / fx), float((v - cy) * z / fy), z,
            float(width[row, col]), float(score[row, col]))
