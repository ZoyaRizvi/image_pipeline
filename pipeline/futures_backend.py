#concurrent.futures example: process a batch of images with multiple filters, 
# using processes for CPU-bound work and threads for I/O-bound work.

import os
import time
import numpy as np
from pathlib import Path
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
    FIRST_COMPLETED,
)
 
from pipeline.numpy_backend import (
    load_image, save_image,
    gaussian_blur, sobel_edges, histogram_equalize,
)

 
def _compute_filters(image_path: str, output_dir: str) -> dict:
    #Load one image and apply all three filters.
    #Returns a dict with timings so we can see per-image performance.
    t0 = time.perf_counter()
    img = load_image(image_path)
    name = Path(image_path).stem
 
    blurred   = gaussian_blur(img)
    edges     = sobel_edges(img)
    equalized = histogram_equalize(img)
 
    save_image(blurred,   f"{output_dir}/{name}_blur.png")
    save_image(edges,     f"{output_dir}/{name}_edges.png")
    save_image(equalized, f"{output_dir}/{name}_eq.png")
 
    return {
        "name":    name,
        "elapsed": time.perf_counter() - t0,
    }
 
 
def process_with_executor(image_paths: list,
                          output_dir: str,
                          max_workers: int = None) -> list:

    if max_workers is None:
        max_workers = os.cpu_count()
 
    results = []
    futures_map = {}
 
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # submit() is non-blocking - it returns immediately with a Future
        for path in image_paths:
            future = executor.submit(_compute_filters, path, output_dir)
            futures_map[future] = path
 
        # as_completed() yields futures one by one as they finish
        for future in as_completed(futures_map):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"  Error processing {futures_map[future]}: {e}")
 
    return results
 
 
# I/O-bound work (loading images)
 
def load_images_threaded(image_paths: list,
                         max_workers: int = 8) -> dict:

    def _load(path):
        return path, load_image(path)
 
    loaded = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_load, p): p for p in image_paths}
        for future in as_completed(futures):
            path, arr = future.result()
            loaded[path] = arr
 
    return loaded
 
 
# load with threads, compute with processes
 
def _blur_array(args):
    #Picklable wrapper for blurring a numpy array
    arr, name, output_dir = args
    result = gaussian_blur(arr)
    save_image(result, f"{output_dir}/{name}_blur.png")
    return name
 
 
def mixed_pipeline(image_paths: list, output_dir: str) -> None:
    """
    Stage 1 (threads):   load all images from disk concurrently
    Stage 2 (processes): blur all images in true parallel
 
    This is a simplified version of what production ML pipelines do:
    data-loading workers (threads/async) feed compute workers (processes/GPU).
 
    OBSERVE:
      Time stage 1 and stage 2 separately. Stage 1 should benefit from
      threading (I/O overlap). Stage 2 won't benefit from threads due to
      GIL, but does from processes.
    """
    print("  Stage 1: loading images with ThreadPoolExecutor...")
    t0 = time.perf_counter()
    arrays = load_images_threaded(image_paths)
    print(f"  Loaded {len(arrays)} images in {time.perf_counter()-t0:.3f}s")
 
    print("  Stage 2: blurring with ProcessPoolExecutor...")
    t0 = time.perf_counter()
    args = [
        (arr, Path(p).stem, output_dir)
        for p, arr in arrays.items()
    ]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        names = list(executor.map(_blur_array, args))
    print(f"  Blurred {len(names)} images in {time.perf_counter()-t0:.3f}s")