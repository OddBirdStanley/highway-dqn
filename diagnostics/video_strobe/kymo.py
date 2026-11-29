"""Kymograph (x-t image) of a decoded MP4: python3 kymo.py MP4 OUT.png [first] [last] [rowscale]
Each output row is one video frame (time runs downward). Per column: white = a dashed lane-line
pixel at that x (dashed rows found per frame), blue = an other-vehicle body, green = ego body.
A stripe pattern that slants to the right going down = stripes moving forward on screen.
For videos recorded after the render fix (6 m dashes every 18 m), set DASH_ROWS=0.2,0.5."""
import os
import sys
import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw

mp4, out = sys.argv[1], sys.argv[2]
frames = [f.astype(int) for f in iio.get_reader(mp4)]
a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
b = int(sys.argv[4]) if len(sys.argv) > 4 else len(frames)
k = int(sys.argv[5]) if len(sys.argv) > 5 else 3
DASH_ROWS = [float(x) for x in os.environ.get("DASH_ROWS", "0.45,0.85").split(",")]  # white share of a dashed row
rows = []
for f in frames[a:b]:
    body = f[22:150]                            # skip the banner band (and the caption strip after the fix)
    white = (body.min(axis=2) > 225)
    frac = white.mean(1)
    dashed = [r for r in range(body.shape[0]) if DASH_ROWS[0] < frac[r] < DASH_ROWS[1]]
    blue = (np.abs(body - [100, 200, 255]).max(axis=2) < 40).any(0)
    green = (np.abs(body - [50, 200, 0]).max(axis=2) < 40).any(0)
    line = np.full((body.shape[1], 3), 90, np.uint8)
    if dashed:
        line[white[dashed].any(0)] = 255
    line[blue] = [60, 140, 255]
    line[green] = [40, 200, 0]
    rows.extend([line] * k)
img = Image.fromarray(np.stack(rows))
d = ImageDraw.Draw(img)
for i in range(0, b - a, 10):
    d.text((2, i * k), f"#{a+i}", fill=(255, 255, 0))
img.save(out)
print(out, img.size)
