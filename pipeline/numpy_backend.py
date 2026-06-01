import numpy as np
from PIL import Image
 
def load_image(path: str) -> np.ndarray:
    """Load any image as float32 in range [0, 255]."""
    img = Image.open(path).convert("L")   # force greyscale for simplicity
    return np.array(img, dtype=np.float32)
 
 
def save_image(arr: np.ndarray, path: str) -> None:
    """Clip to [0,255], convert to uint8, save."""
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(clipped, mode="L").save(path)
 
 
def _make_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """
    Build a 2D Gaussian kernel of shape (size, size).
 
    WHY: A Gaussian kernel is the standard blur kernel — it weights
    nearby pixels more than distant ones, producing a smooth result.
    We build it analytically rather than importing scipy so you can
    see exactly what's happening.
    """
    assert size % 2 == 1, "Kernel size must be odd"
    k = size // 2
    y, x = np.mgrid[-k:k+1, -k:k+1]          # coordinate grid
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()               # normalise so values sum to 1
 
# gaussian blur
 
def gaussian_blur(img: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:

    kernel = _make_gaussian_kernel(size, sigma)
    pad = size // 2
 
    padded = np.pad(img, pad, mode="reflect")
 
    h, w = img.shape
    output = np.zeros_like(img)
 
    for ky in range(size):
        for kx in range(size):
            output += kernel[ky, kx] * padded[ky:ky+h, kx:kx+w]
 
    return output
 
# sobel edge detection
 
def sobel_edges(img: np.ndarray) -> np.ndarray:

    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    Ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32)
 
    padded = np.pad(img, 1, mode="reflect")
    h, w = img.shape
 
    Gx = np.zeros_like(img)
    Gy = np.zeros_like(img)
 
    for ky in range(3):
        for kx in range(3):
            patch = padded[ky:ky+h, kx:kx+w]
            Gx += Kx[ky, kx] * patch
            Gy += Ky[ky, kx] * patch
 
    magnitude = np.sqrt(Gx**2 + Gy**2)
    return magnitude
 
# histogram equalization
 
def histogram_equalize(img: np.ndarray) -> np.ndarray:
    
    img_int = np.clip(img, 0, 255).astype(np.uint8)
 
    # Step 1: histogram (count of each value 0–255)
    hist, _ = np.histogram(img_int.flatten(), bins=256, range=(0, 256))
 
    # Step 2: cumulative distribution function
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0].min()
    total_pixels = img_int.size
 
    # Step 3: equalisation formula — maps old values to new values
    # Formula: new_value = round((cdf(v) - cdf_min) / (total - cdf_min) * 255)
    lut = np.round(
        (cdf - cdf_min) / (total_pixels - cdf_min) * 255
    ).astype(np.uint8)
 
    # Step 4: apply the look-up table to every pixel (vectorised index)
    return lut[img_int].astype(np.float32)
 
 
# run all filters on an image, return results as arrays
 
def process_image(path: str) -> dict:
    """
    Load an image, apply all three filters, return results as arrays.
    Used by every backend so results are comparable.
    """
    img = load_image(path)
    blurred   = gaussian_blur(img)
    edges     = sobel_edges(img)
    equalized = histogram_equalize(img)
    return {"blur": blurred, "edges": edges, "equalized": equalized}
