#ifndef FD_MODEL_H
#define FD_MODEL_H
#include <stdint.h>
/* Raw LightGBM margin (log-odds) for one feature vector of length FD_NFEAT. Generated in fd_model.c. */
float fd_model_score(const float *x);
extern const uint32_t fd_model_bytes;   /* bytes of model arrays (flash) */
#endif
