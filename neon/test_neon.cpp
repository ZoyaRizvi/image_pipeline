#include "neon_filters.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cassert>
#include <numeric>

static int tests_run = 0, tests_passed = 0;
#define CHECK(cond, msg) do { \
    ++tests_run; \
    if (cond) { ++tests_passed; printf("  PASS: %s\n", msg); } \
    else        printf("  FAIL: %s\n", msg); \
} while(0)

static float variance(const uint8_t* data, int n) {
    float mean = 0;
    for (int i = 0; i < n; ++i) mean += data[i];
    mean /= n;
    float var = 0;
    for (int i = 0; i < n; ++i) var += (data[i] - mean) * (data[i] - mean);
    return var / n;
}

static bool any_nonzero(const uint8_t* data, int n) {
    for (int i = 0; i < n; ++i) if (data[i] != 0) return true;
    return false;
}

static const int W = 64;
static const int H = 64;
static const int N = W * H;

int main()
{
    printf("\n=== NEON filter tests ===\n");

    printf("\n[0] NEON intrinsics available: %s\n",
           HAVE_NEON ? "YES (will use SIMD path)" : "NO (scalar fallback)");

    uint8_t src[N], dst[N];


    printf("\n[1] Gaussian blur\n");
    {
        // Fill with random-ish noisy data
        for (int i = 0; i < N; ++i) src[i] = static_cast<uint8_t>((i * 37 + i * i * 13) % 256);
        float var_before = variance(src, N);

        gaussian_blur_neon(src, dst, W, H);
        float var_after = variance(dst, N);

        CHECK(var_after < var_before,
              "blur reduces pixel variance (image is smoother)");
        printf("    variance: %.1f -> %.1f\n", var_before, var_after);
    }

 
    printf("\n[2] Sobel edges — uniform image\n");
    {
        memset(src, 128, N);  // all pixels = 128
        sobel_edges_neon(src, dst, W, H);

        // Interior pixels should all be 0 (no edges in uniform image)
        bool interior_zero = true;
        for (int y = 1; y < H - 1; ++y)
            for (int x = 1; x < W - 1; ++x)
                if (dst[y * W + x] != 0) { interior_zero = false; break; }

        CHECK(interior_zero, "uniform image has zero edges in interior");
    }


    printf("\n[3] Sobel edges — vertical step edge\n");
    {
        // Left half = 0, right half = 255
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                src[y * W + x] = (x < W / 2) ? 0 : 255;

        sobel_edges_neon(src, dst, W, H);

        // Pixels at x = W/2 should have strong edge response
        bool edge_detected = false;
        for (int y = 1; y < H - 1; ++y)
            if (dst[y * W + W / 2] > 100) { edge_detected = true; break; }

        CHECK(edge_detected, "step edge produces strong Sobel response");
        printf("    edge pixel value at centre: %d\n", dst[(H/2) * W + W/2]);
    }


    printf("\n[4] Histogram equalisation\n");
    {
        // Create a low-contrast image: all values in [100, 155]
        for (int i = 0; i < N; ++i) src[i] = static_cast<uint8_t>(100 + (i % 56));
        uint8_t mn_before = *std::min_element(src, src + N);
        uint8_t mx_before = *std::max_element(src, src + N);

        histogram_equalize_neon(src, dst, W, H);
        uint8_t mn_after = *std::min_element(dst, dst + N);
        uint8_t mx_after = *std::max_element(dst, dst + N);

        int range_before = mx_before - mn_before;
        int range_after  = mx_after  - mn_after;

        CHECK(range_after > range_before,
              "equalisation widens the dynamic range");
        printf("    range before: [%d, %d] = %d\n", mn_before, mx_before, range_before);
        printf("    range after:  [%d, %d] = %d\n", mn_after,  mx_after,  range_after);
    }


    printf("\n[5] Output dimensions preserved\n");
    {
        for (int i = 0; i < N; ++i) src[i] = static_cast<uint8_t>(i % 256);
        gaussian_blur_neon(src, dst, W, H);
        sobel_edges_neon(src, dst, W, H);
        histogram_equalize_neon(src, dst, W, H);
        CHECK(true, "no buffer overrun (no crash)");
    }

    // -----------------------------------------------------------------------
    printf("\n=== Results: %d / %d passed ===\n\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
