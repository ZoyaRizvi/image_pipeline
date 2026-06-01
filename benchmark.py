import time
import os
import glob
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving to file
 
from pipeline.numpy_backend  import process_image
from pipeline.mp_backend      import process_images_parallel, blur_image_tiled
from pipeline.futures_backend import process_with_executor, mixed_pipeline
from pipeline.async_backend   import run_async_pipeline
 
 
IMAGE_DIR  = "images"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

 
def get_images():
    paths = sorted(glob.glob(f"{IMAGE_DIR}/*.png"))
    if not paths:
        print("ERROR: No images found. Run `python generate_imgs.py` first.")
        exit(1)
    return paths
 
 
def time_it(label, fn, *args, **kwargs):
    """Run fn(*args, **kwargs), print elapsed time, return (label, seconds)."""
    print(f"\n  Running: {label} ...", end=" ", flush=True)
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"{elapsed:.3f}s")
    return label, elapsed, result
 

def bench_serial(images):
    #Process all images one by one with the NumPy backend.
    for p in images:
        process_image(p)
 
 
def bench_mp_pool(images):
    #Process all images with multiprocessing.Pool.
    process_images_parallel(images, OUTPUT_DIR)
 
 
def bench_mp_pool_half(images):
    #Same but only half the CPU cores — shows scaling.
    n = max(1, mp.cpu_count() // 2)
    process_images_parallel(images, OUTPUT_DIR, num_workers=n)
 
 
def bench_futures(images):
    #Process all images with ProcessPoolExecutor + as_completed.
    process_with_executor(images, OUTPUT_DIR)
 
 
def bench_mixed(images):
    #Thread load + process compute (mixed pipeline).
    mixed_pipeline(images, OUTPUT_DIR)
 
 
def bench_async(images):
    #Full async pipeline (async load + process compute).
    run_async_pipeline(images, OUTPUT_DIR)

 
def bench_tiling():
    from pipeline.numpy_backend import load_image, gaussian_blur
    from pipeline.mp_backend import blur_image_tiled

    img_path = get_images()[0]
    img = load_image(img_path)

    print("\n--- Tiling micro-benchmark (single 512×512 image) ---")

    _, t_serial, _ = time_it("Serial blur (no tiling)", gaussian_blur, img)

    for grid in [(2,2), (4,4)]:
        label = f"Tiled blur {grid[0]}×{grid[1]} grid"
        _, t_tiled, _ = time_it(label, blur_image_tiled, img,
                                 grid_rows=grid[0], grid_cols=grid[1])
        speedup = t_serial / t_tiled if t_tiled > 0 else float("inf")
        print(f"    Speedup vs serial: {speedup:.2f}×")

 
def main():
    images = get_images()
    n = len(images)
    print(f"\n{'='*55}")
    print(f"Benchmark — {n} images, {mp.cpu_count()} CPU cores")
    print(f"{'='*55}")
 
    results = []
 
    results.append(time_it("1. Serial (NumPy baseline)", bench_serial, images))
    results.append(time_it(f"2. mp.Pool ({mp.cpu_count()} workers)", bench_mp_pool, images))
    results.append(time_it(f"3. mp.Pool ({mp.cpu_count()//2} workers, half cores)", bench_mp_pool_half, images))
    results.append(time_it("4. ProcessPoolExecutor + as_completed", bench_futures, images))
    results.append(time_it("5. Mixed (thread load + process compute)", bench_mixed, images))
    results.append(time_it("6. Full async pipeline", bench_async, images))


    # Print summary table
    
    print(f"\n{'='*55}")
    print(f"{'Backend':<40} {'Time':>7}  {'Speedup':>7}")
    print(f"{'-'*55}")
 
    baseline = results[0][1]
    for label, elapsed, _ in results:
        speedup = baseline / elapsed if elapsed > 0 else float("inf")
        marker = "  ◀ baseline" if label == results[0][0] else f"  {speedup:.2f}×"
        print(f"  {label:<38} {elapsed:>6.3f}s {marker}")
 
    print(f"{'='*55}")
    print(f"\nCore count: {mp.cpu_count()}")
    print(f"Images    : {n} × 512×512 px")
 
    
    # Bar chart

    labels   = [r[0].split(". ")[1] if ". " in r[0] else r[0] for r in results]
    times    = [r[1] for r in results]
    speedups = [baseline / t for t in times]
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Python compute backends", fontsize=13)
 
    colors = ["#888780"] + ["#1D9E75"] * (len(results) - 1)
    bars = ax1.barh(labels, times, color=colors, height=0.6)
    ax1.set_xlabel("Wall-clock time (seconds)")
    ax1.set_title("Absolute time")
    ax1.invert_yaxis()
    for bar, t in zip(bars, times):
        ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{t:.3f}s", va="center", fontsize=9)
 
    bars2 = ax2.barh(labels, speedups, color=colors, height=0.6)
    ax2.set_xlabel("Speedup vs serial baseline")
    ax2.set_title("Relative speedup")
    ax2.axvline(x=1, color="#888", linewidth=0.8, linestyle="--")
    ax2.invert_yaxis()
    for bar, s in zip(bars2, speedups):
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                 f"{s:.2f}×", va="center", fontsize=9)
 
    plt.tight_layout()
    chart_path = f"{OUTPUT_DIR}/benchmark_phase1.png"
    plt.savefig(chart_path, dpi=130, bbox_inches="tight")
    print(f"\nChart saved → {chart_path}")
 
    # Run tiling demo
    bench_tiling()
 
 
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()