"""Contact sheet: python3 sheet.py <mp4> <first> <count> <out.png> [step]
Stacks decoded frames vertically with a 4px separator and the frame index drawn at right."""
import sys
import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw

path, first, count, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
step = int(sys.argv[5]) if len(sys.argv) > 5 else 1
frames = [f for f in iio.get_reader(path)]
idx = list(range(first, min(len(frames), first + count * step), step))
rows = []
for i in idx:
    im = Image.fromarray(frames[i]).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle((540, 130, 600, 150), fill=(255, 255, 0))
    d.text((545, 133), f"#{i}", fill=(0, 0, 0))
    rows.append(np.asarray(im))
    rows.append(np.full((4, im.width, 3), 255, np.uint8))
Image.fromarray(np.vstack(rows)).save(out)
print(out, idx)
