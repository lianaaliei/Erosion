/*
 * erosion.c — an island is born, then ten million raindrops carve it.
 *
 * A single-file C99 program (libm only, OpenMP optional) that
 *   1. generates a landscape with domain-warped gradient noise + ridged multifractals,
 *   2. erodes it with a particle-based hydraulic erosion simulation
 *      (every droplet picks up sediment on steep ground, drops it where it slows down),
 *   3. renders it with a heightfield ray marcher: soft shadows, golden-hour sky with clouds,
 *      aerial perspective, slope/altitude materials, sea with Fresnel reflections,
 *   4. writes PNG files with its own PNG encoder.
 *
 * Build:  gcc -O3 -march=native -fopenmp -o erosion erosion.c -lm
 * Run:    ./erosion                       -> render.png (1280x720)
 *         ./erosion --before              -> also before.png (same view, no erosion)
 *         ./erosion --seed 42 -d 3.0      -> other island, 3 million droplets
 *         ./erosion --frames 60 -o fly    -> fly_000.png ... a circling fly-over
 *         ./erosion -n 512 -d 0.6 -s 1    -> quick preview
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define PI 3.14159265358979f

/* ---------------------------------------------------------------- math */
typedef struct { float x, y, z; } V3;
static V3 v3(float x, float y, float z) { V3 r = {x, y, z}; return r; }
static V3 add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static V3 sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static V3 mul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static V3 vmul(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static float len(V3 a) { return sqrtf(dot(a, a)); }
static V3 norm(V3 a) { float l = len(a); return l > 0 ? mul(a, 1.0f / l) : a; }
static float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static float sat(float x) { return clampf(x, 0.0f, 1.0f); }
static float mixf(float a, float b, float t) { return a + (b - a) * t; }
static V3 mix3(V3 a, V3 b, float t) { return add(mul(a, 1.0f - t), mul(b, t)); }
/* smooth ramp from a to b (works for a > b too) */
static float smooth01(float a, float b, float x) {
    float t = sat((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

/* --------------------------------------------------------------- noise */
static float grad_tab[256][2];
static void noise_init(void) {
    for (int i = 0; i < 256; i++) {
        float a = (float)i * (2.0f * PI / 256.0f) + 0.37f * sinf((float)i * 12.9898f);
        grad_tab[i][0] = cosf(a); grad_tab[i][1] = sinf(a);
    }
}
static uint32_t ihash(int x, int y, uint32_t s) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + s * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}
static float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }
static float gcorner(int ix, int iy, float dx, float dy, uint32_t s) {
    uint32_t h = ihash(ix, iy, s) & 255;
    return grad_tab[h][0] * dx + grad_tab[h][1] * dy;
}
/* gradient (Perlin-style) noise, roughly in [-1, 1] */
static float gnoise(float x, float y, uint32_t s) {
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float fx = x - xi, fy = y - yi, u = fade(fx), v = fade(fy);
    float a = gcorner(xi, yi, fx, fy, s), b = gcorner(xi + 1, yi, fx - 1, fy, s);
    float c = gcorner(xi, yi + 1, fx, fy - 1, s), d = gcorner(xi + 1, yi + 1, fx - 1, fy - 1, s);
    return 1.45f * mixf(mixf(a, b, u), mixf(c, d, u), v);
}
static float fbm2(float x, float y, int oct, uint32_t s) {
    float a = 0.5f, sum = 0;
    for (int i = 0; i < oct; i++) {
        sum += a * gnoise(x, y, s + i * 31u);
        x = x * 2.02f + 17.3f; y = y * 2.02f - 9.1f; a *= 0.5f;
    }
    return sum;
}
static float ridged(float x, float y, int oct, uint32_t s) {
    float a = 0.5f, sum = 0, w = 1.0f;
    for (int i = 0; i < oct; i++) {
        float r = 1.0f - fabsf(gnoise(x, y, s + i * 57u));
        r *= r; r *= w;
        w = sat(r * 2.0f);
        sum += r * a;
        x = x * 2.1f + 5.7f; y = y * 2.1f - 3.3f; a *= 0.5f;
    }
    return sum;
}

/* ----------------------------------------------------------- terrain */
static void generate_terrain(float *h, int N, uint32_t seed) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            float px = (float)x / N * 4.0f, py = (float)y / N * 4.0f;
            float wx = fbm2(px + 5.2f, py + 1.3f, 4, seed + 1), wy = fbm2(px + 1.7f, py + 9.2f, 4, seed + 2);
            float qx = px + wx * 1.1f, qy = py + wy * 1.1f;
            float base = 0.5f + 0.5f * fbm2(qx * 0.9f, qy * 0.9f, 6, seed + 3);
            float rid = ridged(qx * 1.3f + 3.1f, qy * 1.3f - 1.7f, 5, seed + 4);
            float mask = smooth01(-0.25f, 0.45f, fbm2(px * 0.55f + 3.0f, py * 0.55f - 2.0f, 3, seed + 5));
            float v = 0.62f * base + 0.50f * rid * (0.25f + 0.75f * mask);
            /* island: fall to the sea at the borders */
            float fx = (float)x / (N - 1), fy = (float)y / (N - 1);
            float d = fminf(fminf(fx, 1 - fx), fminf(fy, 1 - fy));
            float cx = fx - 0.5f, cy = fy - 0.5f;
            float radial = 1.0f - smooth01(0.28f, 0.52f, sqrtf(cx * cx + cy * cy));
            v *= smooth01(0.0f, 0.16f, d) * (0.35f + 0.65f * radial);
            h[(size_t)y * N + x] = v;
        }
    float lo = 1e9f, hi = -1e9f;
    for (size_t i = 0; i < (size_t)N * N; i++) { lo = fminf(lo, h[i]); hi = fmaxf(hi, h[i]); }
    for (size_t i = 0; i < (size_t)N * N; i++) h[i] = powf((h[i] - lo) / (hi - lo), 1.25f);
}

/* --------------------------------------------- hydraulic erosion (particles) */
static uint32_t rng_state = 2463534242u;
static float rnd(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (rng_state & 0xffffff) / 16777216.0f;
}

typedef struct { int off; float w; } Brush;

static void erode(float *m, float *flow, int N, long drops) {
    const int R = 3, MAXLIFE = 70;
    const float inertia = 0.05f, capacity_k = 5.0f, min_slope = 0.004f, deposit_k = 0.3f,
                erode_k = 0.3f, evaporate = 0.012f, gravity = 4.0f;
    /* erosion brush: spread the removal over a small disc so valleys get width */
    Brush brush[64]; int nb = 0; float wsum = 0;
    for (int dy = -R; dy <= R; dy++)
        for (int dx = -R; dx <= R; dx++) {
            float d = sqrtf((float)(dx * dx + dy * dy));
            if (d <= R) { brush[nb].off = dy * N + dx; brush[nb].w = 1.0f - d / R; wsum += brush[nb].w; nb++; }
        }
    for (int i = 0; i < nb; i++) brush[i].w /= wsum;
