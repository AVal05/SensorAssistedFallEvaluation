/* Host test runner: replays a CSV through the exact firmware code.
 *   fd_host <in.csv> <mode> [cancel_sample ...]
 * in.csv rows: ax,ay,az,gx,gy,gz   (mode "units": g and rad/s floats | mode "raw": int16 LSB counts)
 * Output (stdout): "W,<sample>,<window>,<score>,<score_k>,<events>" per evaluated window,
 *                  "E,<sample>,<events>" for non-window events, and "F,<window>,<f0>,...,<f77>" when FD_DUMP_FEATURES is set. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fd_detector.h"
#include "fd_features.h"
#include "fd_model.h"

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s in.csv units|raw [cancel_sample...]\n", argv[0]); return 2; }
  FILE *f = fopen(argv[1], "r"); if (!f) { perror("open"); return 1; }
  int raw = strcmp(argv[2], "raw") == 0, dump = getenv("FD_DUMP_FEATURES") != NULL;
  int ncancel = argc - 3; long *cancel = calloc(ncancel > 0 ? ncancel : 1, sizeof(long));
  for (int i = 0; i < ncancel; i++) cancel[i] = atol(argv[3 + i]);
  static fd_ctx_t c; fd_init(&c);
  char line[512]; long s = -1;
  fprintf(stderr, "model bytes %u, window %d, hop %d, nfeat %d\n", fd_model_bytes, FD_WIN, FD_HOP, FD_NFEAT);
  while (fgets(line, sizeof line, f)) {
    double v[6]; if (sscanf(line, "%lf,%lf,%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) continue;
    s++; int ev;
    if (raw) { int16_t a[3] = {(int16_t)v[0], (int16_t)v[1], (int16_t)v[2]}, g[3] = {(int16_t)v[3], (int16_t)v[4], (int16_t)v[5]}; ev = fd_push_raw(&c, a, g); }
    else { float a[3] = {(float)v[0], (float)v[1], (float)v[2]}, g[3] = {(float)v[3], (float)v[4], (float)v[5]}; ev = fd_push(&c, a, g); }
    for (int i = 0; i < ncancel; i++) if (cancel[i] == s) ev |= fd_user_cancel(&c);
    if (ev & FD_EV_WINDOW) {
      printf("W,%ld,%d,%.9g,%.9g,%d\n", s, c.win_idx - 1, c.score, c.score_k, ev);
      if (dump) {   /* recompute features of the window just evaluated for comparison */
        static float la[FD_WIN][3], lg[FD_WIN][3], ft[FD_NFEAT];
        for (int i = 0; i < FD_WIN; i++) { uint32_t j = (c.head + i) % FD_WIN; memcpy(la[i], c.acc[j], 12); memcpy(lg[i], c.gyr[j], 12); }
        fd_features(la, lg, ft); printf("F,%d", c.win_idx - 1); for (int k = 0; k < FD_NFEAT; k++) printf(",%.9g", ft[k]); printf("\n");
      }
    } else if (ev) printf("E,%ld,%d\n", s, ev);
  }
  fclose(f); free(cancel); return 0;
}
