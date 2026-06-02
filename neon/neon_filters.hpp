#pragma once

#ifdef __ARM_NEON
  #include <arm_neon.h>
  #define HAVE_NEON 1
#else
  #define HAVE_NEON 0
  #warning "Compiling without NEON — scalar fallbacks will be used"
#endif

#include <cstdint>
#include <cstddef>


void gaussian_blur_neon(
    const uint8_t * src, 
    uint8_t * dst,
    int width, 
    int height);


void sobel_edges_neon(
    const uint8_t * src, 
    uint8_t * dst,
    int width, 
    int height);


void histogram_equalize_neon(
    const uint8_t * src, 
    uint8_t * dst,
    int width, 
    int height);


uint8_t* alloc_aligned(size_t bytes);
void     free_aligned(uint8_t * ptr);
