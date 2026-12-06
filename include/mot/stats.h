#pragma once
#include <string>
#include <vector>

namespace mot {

struct Summary {
  size_t n = 0;
  double mean = 0, p50 = 0, p95 = 0, min = 0, max = 0;
};
// Linear-interpolated percentiles (same definition as numpy.percentile default). Empty input -> all zeros, n = 0.
double percentile(std::vector<double> v, double q);
Summary summarize(const std::vector<double>& v);

}  // namespace mot
