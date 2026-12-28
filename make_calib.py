#!/usr/bin/env python3
import json
import os
import cv2
import numpy as np

src_px = np.array([
    [100.0, 100.0],
    [540.0, 100.0],
    [540.0, 380.0],
    [100.0, 380.0],
], dtype=np.float64)

dst_world = np.array([
    [0.28,  0.10],
    [0.28, -0.10],
    [0.16, -0.10],
    [0.16,  0.10],
], dtype=np.float64)

H, _ = cv2.findHomography(src_px, dst_world)
out_path = os.path.expanduser('~/ros2_ws_spu/src/arm_4dof_description/config/calib.json')
os.makedirs(os.path.dirname(out_path), exist_ok=True)

with open(out_path, 'w', encoding='utf-8') as f:
    json.dump({'H': H.tolist()}, f, indent=2)

print(f'Saved {out_path}')
