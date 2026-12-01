#include <math.h>
#include <string.h>
#include "fd_detector.h"
#include "fd_features.h"
#include "fd_model.h"

static float s_lin_acc[FD_WIN][3], s_lin_gyr[FD_WIN][3], s_feat[FD_NFEAT];

void fd_init(fd_ctx_t *c) {
  memset(c, 0, sizeof(*c));
  c->last_onset = -1000000; c->state = FD_IDLE; c->hr_now = NAN;
  fd_features_init();
}

static int on_window(fd_ctx_t *c) {
  int ev = FD_EV_WINDOW;
  for (int i = 0; i < FD_WIN; i++) {               /* linearize ring, oldest first */
    uint32_t j = (c->head + i) % FD_WIN;
    memcpy(s_lin_acc[i], c->acc[j], sizeof(float) * 3); memcpy(s_lin_gyr[i], c->gyr[j], sizeof(float) * 3);
  }
  fd_features(s_lin_acc, s_lin_gyr, s_feat);
  c->score = fd_model_score(s_feat);
  for (int i = FD_PERSIST - 1; i > 0; i--) c->hist[i] = c->hist[i - 1];
  c->hist[0] = c->score;
  float sk = -INFINITY;
  if (c->win_idx >= FD_PERSIST - 1) { sk = c->hist[0]; for (int i = 1; i < FD_PERSIST; i++) if (c->hist[i] < sk) sk = c->hist[i]; }
  c->score_k = sk;
  if (c->state == FD_PENDING) {
    if (--c->pending_left <= 0) { c->state = FD_IDLE; ev |= FD_EV_ALERT; }
  } else if (c->state == FD_IDLE && sk >= FD_THRESHOLD && c->win_idx - c->last_onset >= FD_REFR_HOPS) {
    c->last_onset = c->win_idx; ev |= FD_EV_CANDIDATE;
#if FD_CONFIRM_ENABLED
    c->state = FD_CONFIRMING; c->conf_n = 0; c->conf_still = 0;
#else
    c->state = FD_PENDING; c->pending_left = FD_CANCEL_HOPS;
#endif
  }
  c->win_idx++;
  return ev;
}

int fd_push(fd_ctx_t *c, const float acc_g[3], const float gyr_rad[3]) {
  int ev = 0;
  memcpy(c->acc[c->head], acc_g, sizeof(float) * 3); memcpy(c->gyr[c->head], gyr_rad, sizeof(float) * 3);
  c->head = (c->head + 1) % FD_WIN; c->n++;
#if FD_CONFIRM_ENABLED
  if (c->state == FD_CONFIRMING) {
    float a = sqrtf(acc_g[0] * acc_g[0] + acc_g[1] * acc_g[1] + acc_g[2] * acc_g[2]);
    float g = sqrtf(gyr_rad[0] * gyr_rad[0] + gyr_rad[1] * gyr_rad[1] + gyr_rad[2] * gyr_rad[2]);
    c->conf_n++; if (g < FD_CONFIRM_GYRO && fabsf(a - 1.0f) < FD_CONFIRM_ACCDEV) c->conf_still++;
    if (c->conf_n >= FD_CONFIRM_SAMPLES) {
      if ((float)c->conf_still >= FD_CONFIRM_FRAC * (float)c->conf_n) { c->state = FD_PENDING; c->pending_left = FD_CANCEL_HOPS; }
      else { c->state = FD_IDLE; ev |= FD_EV_REJECTED; }
    }
  }
#endif
  if (c->n >= FD_WIN && (c->n - FD_WIN) % FD_HOP == 0) ev |= on_window(c);
  return ev;
}

int fd_push_raw(fd_ctx_t *c, const int16_t al[3], const int16_t gl[3]) {
  float a[3] = {al[0] * FD_ACC_SENS_G, al[1] * FD_ACC_SENS_G, al[2] * FD_ACC_SENS_G};
  float g[3] = {gl[0] * FD_GYR_SENS_RAD, gl[1] * FD_GYR_SENS_RAD, gl[2] * FD_GYR_SENS_RAD};
  return fd_push(c, a, g);
}

int fd_user_cancel(fd_ctx_t *c) {
  if (c->state == FD_PENDING || c->state == FD_CONFIRMING) { c->state = FD_IDLE; return FD_EV_CANCELLED; }
  return 0;
}

void fd_push_hr(fd_ctx_t *c, float bpm, int valid) {
  if (!valid) return;
  c->hr_now = bpm;
  if (c->state != FD_IDLE) return;                 /* baseline only from idle periods */
  c->hr[c->hr_head] = bpm; c->hr_head = (c->hr_head + 1) % FD_HR_N; if (c->hr_n < FD_HR_N) c->hr_n++;
}

float fd_hr_baseline(const fd_ctx_t *c) {
  if (!c->hr_n) return NAN;
  float v[FD_HR_N]; int n = c->hr_n; memcpy(v, c->hr, sizeof(float) * n);
  for (int i = 1; i < n; i++) { float x = v[i]; int j = i - 1; while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; } v[j + 1] = x; }
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}
