#include "neon_filters.hpp"
#include <cstdint>

extern "C" {


void gaussian_blur_bridge(
    const uint8_t * src,
    uint8_t * dst,
    int width,
    int height)
{
    gaussian_blur_neon(src, dst, width, height);
}

void sobel_edges_bridge(
    const uint8_t * src,
    uint8_t * dst,
    int width,
    int height)
{
    sobel_edges_neon(src, dst, width, height);
}

void histogram_equalize_bridge(
    const uint8_t * src,
    uint8_t * dst,
    int width,
    int height)
{
    histogram_equalize_neon(src, dst, width, height);
}


int neon_available(void)
{
    return HAVE_NEON;
}

}
