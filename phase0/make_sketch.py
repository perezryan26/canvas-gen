"""
Generate a simple test "scribble" sketch for the Phase 0 benchmark.

ControlNet scribble expects WHITE strokes on a BLACK background, so that's
what we produce here. This stands in for what the artist will eventually draw
on the live canvas.

Usage:
    python make_sketch.py                 # writes sketch.png (512x512)
    python make_sketch.py --size 512 --out sketch.png
"""
import argparse
from PIL import Image, ImageDraw


def make_rose_sketch(size: int = 512) -> Image.Image:
    img = Image.new("RGB", (size, size), (0, 0, 0))  # black background
    d = ImageDraw.Draw(img)
    cx, cy = size // 2, int(size * 0.42)
    w = max(2, size // 170)  # stroke width scales with size

    # Concentric spiral-ish petals (a rough rose bud)
    for i, r in enumerate(range(size // 14, size // 4, size // 14)):
        bbox = [cx - r, cy - r, cx + r, cy + r]
        start = 20 * i
        d.arc(bbox, start, start + 300, fill=(255, 255, 255), width=w)

    # Outer petals
    for ang in range(0, 360, 60):
        import math
        r = size // 3
        ex = cx + int(r * math.cos(math.radians(ang)))
        ey = cy + int(r * math.sin(math.radians(ang)))
        d.line([cx, cy, ex, ey], fill=(255, 255, 255), width=w)

    # Stem
    d.line([cx, cy + size // 5, cx - size // 20, int(size * 0.92)],
           fill=(255, 255, 255), width=w)
    # A couple of leaves
    d.line([cx - size // 14, int(size * 0.72), cx - size // 5, int(size * 0.66)],
           fill=(255, 255, 255), width=w)
    d.line([cx - size // 30, int(size * 0.8), cx + size // 8, int(size * 0.76)],
           fill=(255, 255, 255), width=w)
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="sketch.png")
    args = ap.parse_args()
    img = make_rose_sketch(args.size)
    img.save(args.out)
    print(f"Wrote {args.out} ({args.size}x{args.size})")
