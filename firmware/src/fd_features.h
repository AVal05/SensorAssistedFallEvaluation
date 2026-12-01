#ifndef FD_FEATURES_H
#define FD_FEATURES_H
#include "fd_config.h"
/* Mirrors falldet/features.py exactly (same order, same definitions).
 * acc: FD_WIN x 3 sensor-frame acceleration in g (gravity included) ; gyr: FD_WIN x 3 in rad/s.
 * Oldest sample first. out: FD_NFEAT floats. Call fd_features_init() once. */
void fd_features_init(void);
void fd_features(const float acc[FD_WIN][3], const float gyr[FD_WIN][3], float out[FD_NFEAT]);
#endif
