/* Feature extraction — line-by-line mirror of falldet/features.py. Single precision throughout. */
#include <math.h>
#include <string.h>
#include "fd_features.h"

#define PI_F 3.14159265358979f
#define NBIN (FD_WIN / 2 + 1)

static float s_cos[FD_WIN], s_sin[FD_WIN];
static const int s_band_lo[FD_NBANDS] = FD_BAND_LO;
static const int s_band_hi[FD_NBANDS] = FD_BAND_HI;

void fd_features_init(void) {
  for (int n = 0; n < FD_WIN; n++) {
    s_cos[n] = cosf(2.0f * PI_F * (float)n / (float)FD_WIN);
    s_sin[n] = sinf(2.0f * PI_F * (float)n / (float)FD_WIN);
  }
}

static void sort_f(float *v, int n) { /* insertion sort, n <= FD_WIN */
  for (int i = 1; i < n; i++) { float x = v[i]; int j = i - 1; while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; } v[j + 1] = x; }
}

static float pct(const float *sorted, int n, float q) { /* numpy 'linear' */
  float pos = q / 100.0f * (float)(n - 1); int lo = (int)floorf(pos); int hi = lo + 1 < n ? lo + 1 : n - 1;
  float fr = pos - (float)lo; return sorted[lo] + (sorted[hi] - sorted[lo]) * fr;
}

static float *stats(const float *x, int n, float *o) { /* mean,std,min,max,p10,p90,jmean,jmax */
  static float tmp[FD_WIN];
  float s = 0, mn = x[0], mx = x[0];
  for (int i = 0; i < n; i++) { s += x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
  float m = s / (float)n, v = 0;
  for (int i = 0; i < n; i++) { float d = x[i] - m; v += d * d; }
  float jd = 0, jm = 0;
  for (int i = 1; i < n; i++) { float d = fabsf(x[i] - x[i - 1]); jd += d; if (d > jm) jm = d; }
  memcpy(tmp, x, sizeof(float) * n); sort_f(tmp, n);
  o[0] = m; o[1] = sqrtf(v / (float)n); o[2] = mn; o[3] = mx; o[4] = pct(tmp, n, 10.0f); o[5] = pct(tmp, n, 90.0f);
  o[6] = jd / (float)(n - 1) * FD_FS; o[7] = jm * FD_FS;
  return o + 8;
}

static float angle_deg(const float *u, const float *v) {   /* atan2(|u x v|, u.v): stable at small angles */
  float cx = u[1] * v[2] - u[2] * v[1], cy = u[2] * v[0] - u[0] * v[2], cz = u[0] * v[1] - u[1] * v[0];
  float d = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  return atan2f(sqrtf(cx * cx + cy * cy + cz * cz), d) * (180.0f / PI_F);
}

static void mean_vec(const float acc[][3], int i0, int n, float *o) {
  o[0] = o[1] = o[2] = 0; for (int i = i0; i < i0 + n; i++) { o[0] += acc[i][0]; o[1] += acc[i][1]; o[2] += acc[i][2]; }
  o[0] /= (float)n; o[1] /= (float)n; o[2] /= (float)n;
}

void fd_features(const float acc[FD_WIN][3], const float gyr[FD_WIN][3], float out[FD_NFEAT]) {
  static float a[FD_WIN], g[FD_WIN];
  for (int i = 0; i < FD_WIN; i++) {
    a[i] = sqrtf(acc[i][0] * acc[i][0] + acc[i][1] * acc[i][1] + acc[i][2] * acc[i][2]);
    g[i] = sqrtf(gyr[i][0] * gyr[i][0] + gyr[i][1] * gyr[i][1] + gyr[i][2] * gyr[i][2]);
  }
  float *o = out;
  const int ph0[4] = {0, 0, FD_S1, FD_WIN - FD_S1}, phn[4] = {FD_WIN, FD_S1, FD_WIN - 2 * FD_S1, FD_S1};
  for (int p = 0; p < 4; p++) { o = stats(a + ph0[p], phn[p], o); o = stats(g + ph0[p], phn[p], o); }
  int ia = 0, ig = 0, lo = 0, hi = 0; float ga = 0, sa = 0, sg = 0;
  for (int i = 0; i < FD_WIN; i++) {
    if (a[i] > a[ia]) ia = i; if (g[i] > g[ig]) ig = i;
    if (a[i] < 0.7f) lo++; if (a[i] > 1.5f) hi++; ga += g[i]; sa += a[i]; sg += g[i];
  }
  *o++ = (float)ia / FD_FS; *o++ = (float)ig / FD_FS; *o++ = (float)lo / FD_FS; *o++ = (float)hi / FD_FS; *o++ = ga / FD_FS;
  /* spectrum of centred |a| */
  float ma = sa / FD_WIN, mg = sg / FD_WIN, P[NBIN], tot = 0;
  for (int k = 0; k < NBIN; k++) {
    float re = 0, im = 0; int idx = 0;
    for (int n = 0; n < FD_WIN; n++) { float x = a[n] - ma; re += x * s_cos[idx]; im -= x * s_sin[idx]; idx += k; if (idx >= FD_WIN) idx -= FD_WIN; }
    P[k] = re * re + im * im; tot += P[k];
  }
  tot += 1e-9f;
  for (int b = 0; b < FD_NBANDS; b++) { float s = 0; for (int k = s_band_lo[b]; k <= s_band_hi[b]; k++) s += P[k]; *o++ = s / tot; }
  *o++ = logf(tot);
  float va = 0, vg = 0, cov = 0;
  for (int i = 0; i < FD_WIN; i++) { float x = a[i] - ma, y = g[i] - mg; va += x * x; vg += y * y; cov += x * y; }
  *o++ = (cov / FD_WIN) / (sqrtf(va / FD_WIN) * sqrtf(vg / FD_WIN) + 1e-9f);
  /* tilt */
  float g0[3], g1[3], bm[3];
  mean_vec(acc, 0, FD_H, g0); mean_vec(acc, FD_WIN - FD_H, FD_H, g1);
  *o++ = angle_deg(g0, g1);
  float tmax = 0; for (int b = 0; b < FD_NBLK; b++) { mean_vec(acc, b * FD_K, FD_K, bm); float t = angle_deg(g0, bm); if (b == 0 || t > tmax) tmax = t; }
  *o++ = tmax;
  float ang[FD_S1], s = 0, v = 0;
  for (int i = 0; i < FD_S1; i++) { ang[i] = angle_deg(g1, acc[FD_WIN - FD_S1 + i]); s += ang[i]; }
  float m = s / FD_S1; for (int i = 0; i < FD_S1; i++) { float d = ang[i] - m; v += d * d; }
  *o++ = sqrtf(v / FD_S1);
}
