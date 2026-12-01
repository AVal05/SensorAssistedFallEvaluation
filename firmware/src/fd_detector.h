#ifndef FD_DETECTOR_H
#define FD_DETECTOR_H
/* Streaming fall detector. Push every IMU sample at FD_FS; the detector evaluates a window every FD_HOP
 * samples once FD_WIN samples are buffered, then runs:
 *   score >= FD_THRESHOLD for FD_PERSIST consecutive windows  -> CANDIDATE (refractory FD_REFR_HOPS windows)
 *   [optional, FD_CONFIRM_ENABLED] stillness check over FD_CONFIRM_SAMPLES -> PENDING or REJECTED
 *   PENDING: user may cancel for FD_CANCEL_HOPS windows -> ALERT (send BLE) or CANCELLED
 * Reference implementation with identical behaviour: falldet/detector.py (tests compare both). */
#include <stdint.h>
#include "fd_config.h"

enum { FD_EV_WINDOW = 1, FD_EV_CANDIDATE = 2, FD_EV_ALERT = 4, FD_EV_CANCELLED = 8, FD_EV_REJECTED = 16 };
typedef enum { FD_IDLE = 0, FD_CONFIRMING = 1, FD_PENDING = 2 } fd_state_t;
#define FD_HR_N 8

typedef struct {
  float acc[FD_WIN][3], gyr[FD_WIN][3];   /* ring buffer */
  uint32_t head, n;                       /* next write slot, samples pushed */
  int32_t win_idx, last_onset;            /* windows evaluated so far, window index of last candidate */
  float hist[FD_PERSIST];                 /* last FD_PERSIST raw scores */
  float score, score_k;                   /* latest raw score and persistence-filtered score */
  fd_state_t state; int32_t pending_left; uint32_t conf_n, conf_still;
  float hr[FD_HR_N]; uint8_t hr_n, hr_head; float hr_now;   /* PPG module heart rate (logged, not used in decision) */
} fd_ctx_t;

void fd_init(fd_ctx_t *c);
int fd_push(fd_ctx_t *c, const float acc_g[3], const float gyr_rad[3]);          /* returns FD_EV_* bitmask */
int fd_push_raw(fd_ctx_t *c, const int16_t acc_lsb[3], const int16_t gyr_lsb[3]); /* IMU counts -> units via FD_*_SENS */
int fd_user_cancel(fd_ctx_t *c);                                                   /* button: FD_EV_CANCELLED if pending */
void fd_push_hr(fd_ctx_t *c, float bpm, int valid);
float fd_hr_baseline(const fd_ctx_t *c);                                          /* median of last FD_HR_N valid idle readings, NAN if none */
#endif
