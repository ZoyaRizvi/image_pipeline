import numpy as np
from PIL import Image
import os
 
OUTPUT_DIR = "images"
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
NUM_IMAGES = 20       # how many images to generate
SIZE = (512, 512)     # width x height
 
 
def make_gradient(i):
    """Diagonal gradient with noise — good for testing blur/edge kernels."""
    rng = np.random.default_rng(seed=i)
    x = np.linspace(0, 255, SIZE[0], dtype=np.float32)
    y = np.linspace(0, 255, SIZE[1], dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    base = (xx + yy) / 2
    noise = rng.normal(0, 20, SIZE).astype(np.float32)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    return img
 
 
def make_shapes(i):
    """Circles and rectangles on a grey background — good for edge detection."""
    rng = np.random.default_rng(seed=i + 1000)
    canvas = np.full((*SIZE, 3), 180, dtype=np.uint8)
 
    for _ in range(8):
        cx = rng.integers(50, SIZE[0] - 50)
        cy = rng.integers(50, SIZE[1] - 50)
        r  = rng.integers(20, 80)
        color = rng.integers(0, 255, 3).tolist()
        yy, xx = np.ogrid[:SIZE[1], :SIZE[0]]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        canvas[mask] = color
 
    for _ in range(5):
        x1, x2 = sorted(rng.integers(20, SIZE[0] - 20, 2).tolist())
        y1, y2 = sorted(rng.integers(20, SIZE[1] - 20, 2).tolist())
        color = rng.integers(0, 255, 3).tolist()
        canvas[y1:y2, x1:x2] = color
 
    return canvas
 
 
print(f"Generating {NUM_IMAGES} images in ./{OUTPUT_DIR}/ ...")
 
for i in range(NUM_IMAGES):
    if i % 2 == 0:
        arr = make_gradient(i)
        img = Image.fromarray(arr, mode="L")       # greyscale
    else:
        arr = make_shapes(i)
        img = Image.fromarray(arr, mode="RGB")     # colour
 
    path = os.path.join(OUTPUT_DIR, f"img_{i:03d}.png")
    img.save(path)
 
print(f"Done. {NUM_IMAGES} images saved.")
print("Sample file sizes:")
for f in sorted(os.listdir(OUTPUT_DIR))[:3]:
    full = os.path.join(OUTPUT_DIR, f)
    print(f"  {f}  {os.path.getsize(full) / 1024:.1f} KB")
