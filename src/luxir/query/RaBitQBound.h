// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace luxir::rabitq_bound {

// FAISS's factor is a one-sided bound at about 1.9 sigma, which by design a few
// percent of estimates exceed; pruning column reads needs to fail far less
// often, so 1-bit factors are doubled (about 3.8 sigma).  On 200k Cohere
// wiki embeddings (1024 dims, 2000 queries, L2 and cosine, k = 10 and 100) 2x
// returned exactly the fixed-pool results; smaller margins changed some
// queries' top 10.
constexpr float kOneBitMargin = 2.0f;

/// Per-vector error factor of a RaBitQ code, in FAISS's convention: the
/// estimate's error is at most f_error * ||q - c|| with the probability
/// fixed by FAISS's kConstEpsilon (Gao and Long, SIGMOD 2024).  FAISS uses it
/// to skip refinement of multi-bit candidates; pruning column reads needs the
/// bound to hold far more often, so 1-bit factors carry kOneBitMargin.
///
/// FAISS stores f_error only for nb_bits > 1.  A 1-bit code carries
/// ||or - c||^2 (or_minus_c_l2sqr) and dp_multiplier, which determine it:
/// with n = ||or - c||^2 and dp = sum |or_i - c_i|,
///   dp_multiplier = n * sqrt(d) / dp,
///   ratio^2       = n * (d / 4) / (dp / 2)^2 = dp_multiplier^2 / n,
///   f_error       = m * 1.9 * sqrt(n) * sqrt((ratio^2 - 1) / (d - 1)),
/// where m is 2 for L2 and 1 for inner product, matching
/// rabitq_utils::compute_factors_from_intermediates in FAISS.
///
/// n is stored directly for L2.  For inner product FAISS stores n - ||or||^2,
/// so n is recovered only for unit vectors (cosine, ||or|| = 1); the caller
/// passes the recovered n.  Returns infinity when the factors are degenerate,
/// which disables pruning for that vector.
inline float oneBitFError(float n, float dpMultiplier, size_t d, bool innerProduct) {
  constexpr float epsilon = std::numeric_limits<float>::epsilon();
  constexpr float kConstEpsilon = 1.9f;  // FAISS's constant, from the paper
  constexpr float inf = std::numeric_limits<float>::infinity();
  if (!(n >= epsilon) || !std::isfinite(dpMultiplier) || dpMultiplier == 0.0f || d < 2) {
    return inf;
  }
  float ratioSq = dpMultiplier * dpMultiplier / n;
  float err = 0.0f;
  if (ratioSq > 1.0f) {
    err = std::sqrt(n) * kConstEpsilon * std::sqrt((ratioSq - 1.0f) / (float)(d - 1));
  }
  err *= kOneBitMargin * (innerProduct ? 1.0f : 2.0f);
  return std::isfinite(err) ? err : inf;
}

/// Widens a bound for float rounding in the estimate and in the exact
/// distance the host computes, so a vector at the bound is never pruned.
inline float withRoundingSlack(float err, float estimate) {
  return err * (1.0f + 1e-5f) + 1e-6f * std::max(1.0f, std::fabs(estimate));
}

}  // namespace luxir::rabitq_bound
