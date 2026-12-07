#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace sol {

using Vec = std::vector<double>;

struct Sol {
  double i1, i2, tau, d_th, s1_max = 1.0, s2_max = 1.0;

  static double T1(double v, double bz) { return v * v * std::fmax(-bz, 0); }
  static double T2(double v, double bt, double th) {
    return std::pow(v * v * bt * std::sin(th * M_PI / 180), 2);
  }

  Sol& Fit(const Vec& v, const Vec& bz, const Vec& bt, const Vec& th) {
    s1_max = s2_max = 0.0;
    for (std::size_t k = 0; k < v.size(); ++k) {
      s1_max = std::max(s1_max, T1(v[k], bz[k]));
      s2_max = std::max(s2_max, T2(v[k], bt[k], th[k]));
    }
    s1_max = s1_max > 0 ? s1_max : 1.0, s2_max = s2_max > 0 ? s2_max : 1.0;
    return *this;
  }

  std::pair<std::vector<int>, Vec> Predict(const Vec& v, const Vec& bz,
                                           const Vec& bt, const Vec& th) const {
    std::vector<int> alerts(v.size());
    Vec d(v.size());
    for (std::size_t k = 0; k < v.size(); ++k) {
      d[k] = i1 * T1(v[k], bz[k]) / s1_max +
             i2 * T2(v[k], bt[k], th[k]) / s2_max +
             std::exp(-1.0 / tau) * (k ? d[k - 1] : 0.0);
      alerts[k] = d[k] >= d_th;
    }
    return {alerts, d};
  }
};

}  // namespace sol
