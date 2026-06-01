import asyncio
import os
import time
import aiofiles
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import io
 
from pipeline.numpy_backend import (
    gaussian_blur, sobel_edges, histogram_equalize, save_image
)

 
async def load_image_async(path: str) -> tuple[str, np.ndarray]:
    """
    Read an image file asynchronously using aiofiles.
 
    aiofiles wraps blocking file I/O in a thread so the event loop
    isn't blocked while waiting for bytes from disk.
 
    Returns (path, array) tuple.
    """
    async with aiofiles.open(path, "rb") as f:
        raw_bytes = await f.read() # non-blocking read
 
    # PIL can't work async, but the actual decode is fast CPU work
    # so we do it synchronously after the await
    img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    arr = np.array(img, dtype=np.float32)
    return path, arr
 
 
async def load_all_async(image_paths: list) -> dict:

    tasks = [load_image_async(p) for p in image_paths]
    results = await asyncio.gather(*tasks)
    return dict(results)   # path → array

# CPU compute in process pool from async context
 
def _apply_all_filters(args) -> str:

    name, arr_bytes, shape, output_dir = args
    arr = np.frombuffer(arr_bytes, dtype=np.float32).reshape(shape)
 
    blurred   = gaussian_blur(arr)
    edges     = sobel_edges(arr)
    equalized = histogram_equalize(arr)
 
    save_image(blurred,   f"{output_dir}/{name}_blur.png")
    save_image(edges,     f"{output_dir}/{name}_edges.png")
    save_image(equalized, f"{output_dir}/{name}_eq.png")
    return name
 
 
async def compute_async(name: str,
                        arr: np.ndarray,
                        output_dir: str,
                        executor: ProcessPoolExecutor,
                        loop: asyncio.AbstractEventLoop) -> str:

    args = (name, arr.tobytes(), arr.shape, output_dir)
    result = await loop.run_in_executor(executor, _apply_all_filters, args)
    return result
 
 
async def _run_pipeline(image_paths: list, output_dir: str) -> list:

    loop = asyncio.get_running_loop()
    n_workers = os.cpu_count()
 
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # Start all loads concurrently
        load_tasks = {
            asyncio.create_task(load_image_async(p)): p
            for p in image_paths
        }
 
        compute_tasks = []
        # As each load finishes, immediately submit to process pool
        for coro in asyncio.as_completed(load_tasks.keys()):
            path, arr = await coro
            name = Path(path).stem
            compute_task = asyncio.create_task(
                compute_async(name, arr, output_dir, executor, loop)
            )
            compute_tasks.append(compute_task)
 
        results = await asyncio.gather(*compute_tasks)
 
    return results
 
 
def run_async_pipeline(image_paths: list, output_dir: str) -> list:

    return asyncio.run(_run_pipeline(image_paths, output_dir))
 
 
def run_async_load_only(image_paths: list) -> dict:
    """Load all images async, return arrays. No compute."""
    return asyncio.run(load_all_async(image_paths))
