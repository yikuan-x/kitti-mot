// Reads cases from stdin: "T" then T times: "R C" followed by R*C numbers.
// For each case prints: "<total> <npairs> r:c r:c ..."  (used by tools/check_hungarian.py)
#include <cstdio>
#include <iostream>
#include <vector>
#include "mot/hungarian.h"

int main() {
  int T;
  if (!(std::cin >> T)) return 2;
  while (T-- > 0) {
    int R, C;
    std::cin >> R >> C;
    std::vector<double> m(static_cast<size_t>(R) * C);
    for (auto& x : m) std::cin >> x;
    const auto a = mot::hungarian(m, R, C);
    std::printf("%.17g %zu", a.totalCost, a.pairs.size());
    for (const auto& p : a.pairs) std::printf(" %d:%d", p.first, p.second);
    std::printf("\n");
  }
  return 0;
}
