import multiprocessing as mp
import numpy as np
from pathlib import Path
from typing import List
 
from pipeline.numpy_backend import (
    load_image, save_image,
    gaussian_blur, sobel_edges, histogram_equalize,
)
 
 
def _process_one_image(args):
    """
    Worker function: must be a module-level function (not a lambda or
    nested function) so multiprocessing can pickle it across processes.
 
    Receives a (input_path, output_dir) tuple.
    """
    input_path, output_dir = args
    img  = load_image(input_path)
    name = Path(input_path).stem
 
    blurred   = gaussian_blur(img)
    edges     = sobel_edges(img)
    equalized = histogram_equalize(img)
 
    save_image(blurred,   f"{output_dir}/{name}_blur.png")
    save_image(edges,     f"{output_dir}/{name}_edges.png")
    save_image(equalized, f"{output_dir}/{name}_eq.png")
 
    return name   # return something small, not the whole array
 
 
def process_images_parallel(
        image_paths: List[str],
        output_dir: str,
        num_workers: int = None) -> List[str]:
    
    if num_workers is None:
        num_workers = mp.cpu_count()
 
    args = [(p, output_dir) for p in image_paths]
 
    # Pool.map blocks until all tasks are done and returns results in order
    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(_process_one_image, args)
 
    return results
 
 
def _split_into_tiles(img: np.ndarray, rows: int, cols: int):
    """
    Split image into a grid of (rows × cols) tiles.
    Returns list of (tile_array, row_index, col_index, tile_height, tile_width).
    We store row/col so we can reassemble the image afterwards.
    """
    h, w = img.shape
    tile_h = h // rows
    tile_w = w // cols
    tiles = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * tile_h, (r + 1) * tile_h
            x0, x1 = c * tile_w, (c + 1) * tile_w
            tiles.append((img[y0:y1, x0:x1].copy(), r, c, tile_h, tile_w))
    return tiles
 
 
def _blur_tile(args):
    tile, r, c, th, tw = args
    return gaussian_blur(tile), r, c
 
 
def _reassemble_tiles(tile_results, rows: int, cols: int,
                      tile_h: int, tile_w: int) -> np.ndarray:
    """Stitch processed tiles back into one full image."""
    output = np.zeros((rows * tile_h, cols * tile_w), dtype=np.float32)
    for tile, r, c in tile_results:
        y0, y1 = r * tile_h, (r + 1) * tile_h
        x0, x1 = c * tile_w, (c + 1) * tile_w
        output[y0:y1, x0:x1] = tile
    return output
 
 
def blur_image_tiled(
        img: np.ndarray,
        grid_rows: int = 4,
        grid_cols: int = 4,
        num_workers: int = None) -> np.ndarray:
    
    if num_workers is None:
        num_workers = mp.cpu_count()
 
    tile_h = img.shape[0] // grid_rows
    tile_w = img.shape[1] // grid_cols
 
    tiles = _split_into_tiles(img, grid_rows, grid_cols)
 
    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(_blur_tile, tiles)
 
    return _reassemble_tiles(results, grid_rows, grid_cols, tile_h, tile_w)
