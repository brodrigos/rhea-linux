#!/usr/bin/env python
"""2D scan: correlate source thumbnails (s2d) against TVAI thumbnails (t2d)
to find where the two files' content actually matches.

s2d/sNNN.png  <- source frames 3300..3900 step 10  (NNN = 1 + (n-3300)/10)
t2d/tNNN.png  <- tvai frames   6600..7800 step 20  (NNN = 1 + (n-6600)/20)
"""
import glob
import numpy as np
from PIL import Image

def load(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64)

def corr(a, b):
    af = a - a.mean(); bf = b - b.mean()
    sa, sb = af.std(), bf.std()
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    return float((af * bf).mean() / (sa * sb))

srcs = sorted(glob.glob("s2d/s*.png"))
tvais = sorted(glob.glob("t2d/t*.png"))
S = [load(p) for p in srcs]
T = [load(p) for p in tvais]

# correlation matrix, downsampled to every 3rd for speed
M = np.zeros((len(S), len(T)))
for i, a in enumerate(S):
    for j, b in enumerate(T):
        M[i, j] = corr(a, b)

# best matches per source frame
print("src frame : best tvai frame : corr")
for i in range(len(S)):
    j = int(np.argmax(M[i]))
    sn = 3300 + i * 10
    tn = 6600 + j * 20
    print(f"{sn:5d} : {tn:5d} : {M[i, j]:+.3f}")

# global best
i, j = np.unravel_index(np.argmax(M), M.shape)
print(f"\nglobal best: src {3300+i*10} vs tvai {6600+j*20} corr {M[i, j]:+.3f}")