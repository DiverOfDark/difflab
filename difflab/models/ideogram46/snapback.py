# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""diffusers' `pipelines/ideogram4_6/snapback.py` at 7db8167, its `diff_snapback` at the pipeline's own defaults."""

import cv2
import numpy as np
from PIL import Image

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def snapback(output: Image.Image, reference: Image.Image) -> Image.Image:
    """`output` with the pixels the edit did not change taken back from `reference`."""
    out = np.asarray(output.convert("RGB"), np.float32)
    ref_img = reference.convert("RGB")
    if ref_img.size != output.size:
        ref_img = ref_img.resize(output.size, Image.Resampling.LANCZOS)
    ref = np.asarray(ref_img, np.float32)

    d = cv2.GaussianBlur(np.abs(out - ref).mean(-1), (0, 0), BLUR)
    core = (d >= CHANGE_THRESHOLD).astype(np.uint8)

    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / FEATHER, 0.0, 1.0)
    a = a * a * (3 - 2 * a)

    if core.any():
        ksz = 2 * max(round(FEATHER), 1) + 1
        ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        ring = cv2.dilate(core, ellipse).astype(bool) & ~core.astype(bool)
        if ring.sum() > 50:
            lo_lab = _to_lab(out.astype(np.uint8))
            lr_lab = _to_lab(ref.astype(np.uint8))
            for c in range(3):
                lo_lab[..., c] += float(lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean())
            out = np.asarray(_from_lab(lo_lab), np.float32)

    blend = a[..., None]
    res = ref * (1 - blend) + out * blend
    return Image.fromarray(res.clip(0, 255).astype(np.uint8))


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))


def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))
