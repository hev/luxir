// SPDX-License-Identifier: Apache-2.0
#include "luxir/codec/TieredQ.h"
#include <gtest/gtest.h>
#include <cmath>
#include <numeric>
#include <random>

using luxir::TieredQ;

TEST(TieredQTest, varianceBudget) {
  const float variance[] = {100, 4, 1, .001f};
  auto bits = TieredQ::allocate(variance, 7);
  EXPECT_EQ(std::accumulate(bits.begin(), bits.end(), 0), 7);
  EXPECT_GT(bits[0], bits[1]);
  EXPECT_EQ(bits.back(), 0);
  EXPECT_EQ(TieredQ::allocate(variance, 32), std::vector<uint8_t>(4, 8));
}

TEST(TieredQTest, roundTripAndGate) {
  constexpr int dims = 64;
  std::mt19937 rng(17);
  std::normal_distribution<float> normal;
  std::vector<float> data(1024 * dims);
  for (size_t i = 0; i < data.size(); i += dims) {
    float norm = 0;
    for (int j = 0; j < dims; j++) {
      float x = data[i + j] = normal(rng) + .1f;
      norm += x * x;
    }
    for (int j = 0; j < dims; j++) data[i + j] /= std::sqrt(norm);
  }
  auto bytes = TieredQ::build(data, dims, 8, 2).write();
  auto index = TieredQ::read(bytes);
  auto rotated = index.transform(data.data());
  auto restored = index.transform(rotated.data(), true);
  for (int i = 0; i < dims; i++) EXPECT_NEAR(restored[i], data[i], 2.e-6);
  for (int j = 0; j < 10; j++) {
    auto q = data.data() + j * dims;
    auto scalar = index.search(q, 10, 8, false, false);
    auto full = index.search(q, 10, 8, false);
    auto gated = index.search(q, 10, 8);
    ASSERT_EQ(full.size(), 10u);
    EXPECT_EQ(full, gated);
    for (int i = 0; i < 10; i++) {
      EXPECT_EQ(full[i].second, scalar[i].second);
      EXPECT_NEAR(full[i].first, scalar[i].first, 1.e-6);
    }
  }
  bytes.pop_back();
  EXPECT_THROW(TieredQ::read(bytes), std::runtime_error);
}

TEST(TieredQTest, tinySegmentAndFilteredRanks) {
  const float rows[] = {1, 0, 0, 1, -1, 0};
  auto index = TieredQ::build(rows, 2, 1000, 1.25f);
  auto bytes = index.write();
  auto reopened = TieredQ::read(bytes);
  EXPECT_EQ(reopened.nlist(), 3);
  EXPECT_EQ(reopened.write(), bytes);
  EXPECT_EQ(index.search(rows, 3, 3), reopened.search(rows, 3, 3));
  auto filtered = reopened.search(rows, 3, 3, true, true, [](uint32_t rank) { return rank == 1; });
  ASSERT_EQ(filtered.size(), 1u);
  EXPECT_EQ(filtered[0].second, 1u);
}
