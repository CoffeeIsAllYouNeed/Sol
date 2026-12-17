#ifndef SOL_H
#define SOL_H

#include <math.h>
#include <stddef.h>

typedef struct {
  double i1, i2, tau, d_th, s1_max, s2_max;
} Sol;

static inline double sol_t1(double v, double bz) { return v * v * fmax(-bz, 0.0); }

static inline double sol_t2(double v, double bt, double th) {
  double x = v * v * bt * sin(th * 3.14159265358979323846 / 180.0);
  return x * x;
}

static inline void sol_fit(Sol* m, const double* v, const double* bz, const double* bt, const double* th, size_t n) {
  m->s1_max = 0.0, m->s2_max = 0.0;
  for (size_t k = 0; k < n; ++k) {
    m->s1_max = fmax(m->s1_max, sol_t1(v[k], bz[k]));
    m->s2_max = fmax(m->s2_max, sol_t2(v[k], bt[k], th[k]));
  }
  if (m->s1_max <= 0.0) m->s1_max = 1.0;
  if (m->s2_max <= 0.0) m->s2_max = 1.0;
}

static inline void sol_predict(const Sol* m, const double* v, const double* bz, const double* bt, const double* th, size_t n, int* storms, double* d) {
  double a = exp(-1.0 / m->tau), prev = 0.0;
  for (size_t k = 0; k < n; ++k) {
    d[k] = m->i1 * sol_t1(v[k], bz[k]) / m->s1_max + m->i2 * sol_t2(v[k], bt[k], th[k]) / m->s2_max + a * prev;
    prev = d[k];
    storms[k] = d[k] >= m->d_th;
  }
}

#endif
