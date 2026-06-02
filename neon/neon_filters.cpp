#include "neon_filters.hpp"
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <cstdio>

uint8_t* alloc_aligned(size_t bytes) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 16, bytes) != 0) return nullptr;
    return reinterpret_cast<uint8_t*>(ptr);
}

void free_aligned(uint8_t* ptr) {
    free(ptr);
}

#if HAVE_NEON


static void blur_row_neon(
    const uint8_t * row_above,
    const uint8_t * row_curr,
    const uint8_t * row_below,
    uint8_t *       out,
    int            width)
{

    int x = 1;  // start at 1, end at width-1 (border pixels handled separately)

    for (; x <= width - 17; x += 16) {
        // Load 3 rows × 3 column offsets (left, centre, right) for 16 pixels
        uint8x16_t a_l = vld1q_u8(row_above + x - 1);
        uint8x16_t a_c = vld1q_u8(row_above + x    );
        uint8x16_t a_r = vld1q_u8(row_above + x + 1);

        uint8x16_t m_l = vld1q_u8(row_curr  + x - 1);
        uint8x16_t m_c = vld1q_u8(row_curr  + x    );
        uint8x16_t m_r = vld1q_u8(row_curr  + x + 1);

        uint8x16_t b_l = vld1q_u8(row_below + x - 1);
        uint8x16_t b_c = vld1q_u8(row_below + x    );
        uint8x16_t b_r = vld1q_u8(row_below + x + 1);


        uint16x8_t acc_lo, acc_hi;

        // above-left × 1
        acc_lo = vmovl_u8(vget_low_u8(a_l));
        acc_hi = vmovl_u8(vget_high_u8(a_l));

        // above-centre × 2: add twice to avoid needing a separate multiply
        uint16x8_t ac_lo = vmovl_u8(vget_low_u8(a_c));
        uint16x8_t ac_hi = vmovl_u8(vget_high_u8(a_c));
        acc_lo = vaddq_u16(acc_lo, ac_lo);
        acc_lo = vaddq_u16(acc_lo, ac_lo);  // ×2
        acc_hi = vaddq_u16(acc_hi, ac_hi);
        acc_hi = vaddq_u16(acc_hi, ac_hi);

        // above-right × 1
        acc_lo = vaddq_u16(acc_lo, vmovl_u8(vget_low_u8(a_r)));
        acc_hi = vaddq_u16(acc_hi, vmovl_u8(vget_high_u8(a_r)));

        // middle-left × 2
        uint16x8_t ml_lo = vmovl_u8(vget_low_u8(m_l));
        uint16x8_t ml_hi = vmovl_u8(vget_high_u8(m_l));
        acc_lo = vaddq_u16(acc_lo, ml_lo);
        acc_lo = vaddq_u16(acc_lo, ml_lo);
        acc_hi = vaddq_u16(acc_hi, ml_hi);
        acc_hi = vaddq_u16(acc_hi, ml_hi);

        // middle-centre × 4
        uint16x8_t mc_lo = vmovl_u8(vget_low_u8(m_c));
        uint16x8_t mc_hi = vmovl_u8(vget_high_u8(m_c));
        acc_lo = vaddq_u16(acc_lo, mc_lo);
        acc_lo = vaddq_u16(acc_lo, mc_lo);
        acc_lo = vaddq_u16(acc_lo, mc_lo);
        acc_lo = vaddq_u16(acc_lo, mc_lo);  // ×4
        acc_hi = vaddq_u16(acc_hi, mc_hi);
        acc_hi = vaddq_u16(acc_hi, mc_hi);
        acc_hi = vaddq_u16(acc_hi, mc_hi);
        acc_hi = vaddq_u16(acc_hi, mc_hi);

        // middle-right × 2
        uint16x8_t mr_lo = vmovl_u8(vget_low_u8(m_r));
        uint16x8_t mr_hi = vmovl_u8(vget_high_u8(m_r));
        acc_lo = vaddq_u16(acc_lo, mr_lo);
        acc_lo = vaddq_u16(acc_lo, mr_lo);
        acc_hi = vaddq_u16(acc_hi, mr_hi);
        acc_hi = vaddq_u16(acc_hi, mr_hi);

        // below-left × 1
        acc_lo = vaddq_u16(acc_lo, vmovl_u8(vget_low_u8(b_l)));
        acc_hi = vaddq_u16(acc_hi, vmovl_u8(vget_high_u8(b_l)));

        // below-centre × 2
        uint16x8_t bc_lo = vmovl_u8(vget_low_u8(b_c));
        uint16x8_t bc_hi = vmovl_u8(vget_high_u8(b_c));
        acc_lo = vaddq_u16(acc_lo, bc_lo);
        acc_lo = vaddq_u16(acc_lo, bc_lo);
        acc_hi = vaddq_u16(acc_hi, bc_hi);
        acc_hi = vaddq_u16(acc_hi, bc_hi);

        // below-right × 1
        acc_lo = vaddq_u16(acc_lo, vmovl_u8(vget_low_u8(b_r)));
        acc_hi = vaddq_u16(acc_hi, vmovl_u8(vget_high_u8(b_r)));

        // Normalise: divide by 16 = right-shift by 4
        acc_lo = vshrq_n_u16(acc_lo, 4);
        acc_hi = vshrq_n_u16(acc_hi, 4);


        uint8x8_t  out_lo = vmovn_u16(acc_lo);
        uint8x8_t  out_hi = vmovn_u16(acc_hi);
        uint8x16_t result = vcombine_u8(out_lo, out_hi);
        vst1q_u8(out + x, result);
    }

    // Scalar cleanup for remaining pixels (< 16 at the right edge)
    for (; x < width - 1; ++x) {
        int val =
            (int)row_above[x-1]     + 2*(int)row_above[x]   + (int)row_above[x+1] +
            2*(int)row_curr[x-1]    + 4*(int)row_curr[x]    + 2*(int)row_curr[x+1] +
            (int)row_below[x-1]     + 2*(int)row_below[x]   + (int)row_below[x+1];
        out[x] = static_cast<uint8_t>(val >> 4);
    }
}

void gaussian_blur_neon(const uint8_t* src, uint8_t* dst,
                         int width, int height)
{
    // Copy border rows unchanged
    memcpy(dst, src, width);
    memcpy(dst + (height - 1) * width, src + (height - 1) * width, width);

    for (int y = 1; y < height - 1; ++y) {
        const uint8_t* above = src + (y - 1) * width;
        const uint8_t* curr  = src +  y      * width;
        const uint8_t* below = src + (y + 1) * width;
        uint8_t*       out   = dst +  y      * width;

        // Border pixels (x=0 and x=width-1) scalar
        out[0] = curr[0];
        out[width-1] = curr[width-1];

        blur_row_neon(above, curr, below, out, width);
    }
}

#else

// Scalar fallback (non-ARM builds)
void gaussian_blur_neon(const uint8_t* src, uint8_t* dst,
                         int width, int height)
{
    memcpy(dst, src, width * height);
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            int val =
                (int)src[(y-1)*width+(x-1)] + 2*(int)src[(y-1)*width+x] + (int)src[(y-1)*width+(x+1)] +
                2*(int)src[y*width+(x-1)]   + 4*(int)src[y*width+x]     + 2*(int)src[y*width+(x+1)]   +
                (int)src[(y+1)*width+(x-1)] + 2*(int)src[(y+1)*width+x] + (int)src[(y+1)*width+(x+1)];
            dst[y*width+x] = static_cast<uint8_t>(val >> 4);
        }
    }
}

#endif

#if HAVE_NEON

void sobel_edges_neon(const uint8_t* src, uint8_t* dst,
                       int width, int height)
{
    memset(dst, 0, width * height);

    for (int y = 1; y < height - 1; ++y) {
        const uint8_t* r0 = src + (y - 1) * width;  // row above
        const uint8_t* r1 = src +  y      * width;  // current row
        const uint8_t* r2 = src + (y + 1) * width;  // row below
        uint8_t*       od = dst +  y      * width;

        int x = 1;
        for (; x <= width - 17; x += 16) {

            // Process lo half (8 pixels)
            for (int half = 0; half < 2; ++half) {
                int xh = x + half * 8;

                // Load 8 pixels from each of 9 positions
                uint8x8_t r0l = vld1_u8(r0 + xh - 1);
                uint8x8_t r0c = vld1_u8(r0 + xh    );
                uint8x8_t r0r = vld1_u8(r0 + xh + 1);
                uint8x8_t r1l = vld1_u8(r1 + xh - 1);
                uint8x8_t r1r = vld1_u8(r1 + xh + 1);
                uint8x8_t r2l = vld1_u8(r2 + xh - 1);
                uint8x8_t r2c = vld1_u8(r2 + xh    );
                uint8x8_t r2r = vld1_u8(r2 + xh + 1);

                // Widen to int16 for signed arithmetic
                int16x8_t i_r0l = vreinterpretq_s16_u16(vmovl_u8(r0l));
                int16x8_t i_r0c = vreinterpretq_s16_u16(vmovl_u8(r0c));
                int16x8_t i_r0r = vreinterpretq_s16_u16(vmovl_u8(r0r));
                int16x8_t i_r1l = vreinterpretq_s16_u16(vmovl_u8(r1l));
                int16x8_t i_r1r = vreinterpretq_s16_u16(vmovl_u8(r1r));
                int16x8_t i_r2l = vreinterpretq_s16_u16(vmovl_u8(r2l));
                int16x8_t i_r2c = vreinterpretq_s16_u16(vmovl_u8(r2c));
                int16x8_t i_r2r = vreinterpretq_s16_u16(vmovl_u8(r2r));

                // Gx = -r0l + r0r - 2*r1l + 2*r1r - r2l + r2r
                int16x8_t gx = vsubq_s16(i_r0r, i_r0l);
                gx = vaddq_s16(gx, vshlq_n_s16(vsubq_s16(i_r1r, i_r1l), 1));
                gx = vaddq_s16(gx, vsubq_s16(i_r2r, i_r2l));

                // Gy = -r0l - 2*r0c - r0r + r2l + 2*r2c + r2r
                int16x8_t gy = vsubq_s16(i_r2l, i_r0l);
                gy = vaddq_s16(gy, vshlq_n_s16(vsubq_s16(i_r2c, i_r0c), 1));
                gy = vaddq_s16(gy, vsubq_s16(i_r2r, i_r0r));

                // Magnitude approximation: |Gx| + |Gy| (cheaper than sqrt)
                int16x8_t mag = vaddq_s16(vabsq_s16(gx), vabsq_s16(gy));

                // Saturating narrow: clamp to [0,255] and pack to uint8
                uint8x8_t result = vqmovun_s16(mag);
                vst1_u8(od + xh, result);
            }

            x += 8;  // inner loop covered 16 pixels in 2×8 halves
        }

        // Scalar remainder
        for (int xs = (x < 1 ? 1 : x); xs < width - 1; ++xs) {
            int gx = -(int)r0[xs-1] + (int)r0[xs+1]
                   - 2*(int)r1[xs-1] + 2*(int)r1[xs+1]
                   - (int)r2[xs-1] + (int)r2[xs+1];
            int gy = -(int)r0[xs-1] - 2*(int)r0[xs] - (int)r0[xs+1]
                   + (int)r2[xs-1] + 2*(int)r2[xs] + (int)r2[xs+1];
            int mag = std::abs(gx) + std::abs(gy);
            od[xs] = static_cast<uint8_t>(std::min(mag, 255));
        }
    }
}

#else

void sobel_edges_neon(const uint8_t* src, uint8_t* dst,
                       int width, int height)
{
    memset(dst, 0, width * height);
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            int gx = -(int)src[(y-1)*width+(x-1)] + (int)src[(y-1)*width+(x+1)]
                     -2*(int)src[y*width+(x-1)]   + 2*(int)src[y*width+(x+1)]
                     -(int)src[(y+1)*width+(x-1)] + (int)src[(y+1)*width+(x+1)];
            int gy = -(int)src[(y-1)*width+(x-1)] - 2*(int)src[(y-1)*width+x] - (int)src[(y-1)*width+(x+1)]
                     +(int)src[(y+1)*width+(x-1)] + 2*(int)src[(y+1)*width+x] + (int)src[(y+1)*width+(x+1)];
            int mag = std::abs(gx) + std::abs(gy);
            dst[y*width+x] = static_cast<uint8_t>(std::min(mag, 255));
        }
    }
}

#endif


void histogram_equalize_neon(const uint8_t* src, uint8_t* dst,
                               int width, int height)
{
    int n = width * height;

    // Step 1: Build histogram (sequential - scatter is hard to vectorise)
    uint32_t hist[256] = {};
    for (int i = 0; i < n; ++i) hist[src[i]]++;

    // Step 2: CDF + build 256-entry LUT
    uint8_t lut[256];
    uint32_t cdf = 0;
    uint32_t cdf_min = 0;
    // Find first non-zero bin
    for (int i = 0; i < 256; ++i) {
        if (hist[i] > 0) { cdf_min = hist[i]; cdf = hist[i]; break; }
    }
    // Redo the CDF properly
    uint32_t running = 0;
    bool found_min = false;
    uint32_t min_cdf = 0;
    for (int i = 0; i < 256; ++i) {
        running += hist[i];
        if (!found_min && running > 0) { min_cdf = running - hist[i] + hist[i]; found_min = true; }
        // standard formula: lut[v] = round((cdf[v] - cdf_min) / (n - cdf_min) * 255)
        if (n - min_cdf == 0)
            lut[i] = static_cast<uint8_t>(i);
        else
            lut[i] = static_cast<uint8_t>(
                std::min(255.0f,
                    std::round((float)(running - min_cdf) /
                               (float)(n - min_cdf) * 255.0f)));
    }

    // Step 3: Apply LUT to every pixel
#if HAVE_NEON
    int i = 0;
    for (; i <= n - 16; i += 16) {
        uint8x16_t pixels = vld1q_u8(src + i);
        uint8x16_t result = vdupq_n_u8(0);  // accumulator

        for (int bank = 0; bank < 16; ++bank) {
            // Load 16 LUT entries for this bank
            uint8x16_t table = vld1q_u8(lut + bank * 16);

            uint8x16_t shifted = vsubq_u8(pixels, vdupq_n_u8(bank * 16));

            // Table lookup: if shifted[i] >= 16, result is 0 (out of range)
            uint8x16_t looked_up = vqtbl1q_u8(table, shifted);

            // OR in this bank's contribution
            result = vorrq_u8(result, looked_up);
        }

        vst1q_u8(dst + i, result);
    }
    // Scalar tail
    for (; i < n; ++i) dst[i] = lut[src[i]];

#else
    // Scalar fallback
    for (int i = 0; i < n; ++i) dst[i] = lut[src[i]];
#endif
}
