#!/usr/bin/env python
"""PSNR: Gopaz Rhea 4x (downscaled to 1080p) vs TVAI output.

Pairing (content-aligned): TVAI frame 2k corresponds to source frame k
(TVAI retimed 29.97 -> 60 as an exact 2x). tvai/pNN.png holds source
frames 3596..3625 (even tvai frames 7192..7250); out/fNN.png holds the
matching Gopaz outputs. Both 1-based, NN = i+1 for i in 0..29.
"""
import sys
import numpy as np
from PIL import Image

def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)

def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 * 255.0 / mse)

def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "lanczos"
    vals = []
    for i in range(30):
        a = load(f"out/f{i+1:02d}.png")
        b = load(f"tvai/p{i+1:02d}.png")
        p = psnr(a, b)
        vals.append(p)
        print(f"  frame {i:2d} (src 3596+{i:2d} -> tvai {7192+2*i}): {p:6.2f}")
    v = np.array(vals)
    print(f"== {variant}: mean={v.mean():.2f} min={v.min():.2f} max={v.max():.2f} median={np.median(v):.2f}")

main()