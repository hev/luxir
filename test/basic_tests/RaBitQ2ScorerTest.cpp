// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFRaBitQ.h>

#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/query/RaBitQ2Scorer.h"
#include "luxir/util/PackedIds.h"

using namespace luxir;

namespace {

// One list of normalized vectors around a centroid, coded as the builder codes them.
struct List {
  size_t dims, rows;
  bool ip;
  std::vector<float> centroid, x, query;
  std::vector<uint8_t> codes;
  std::vector<uint32_t> ids;
  std::unique_ptr<faiss::IndexFlat> quantizer;
  std::unique_ptr<faiss::IndexIVFRaBitQ> index;

  List(size_t dims, size_t rows, bool ip, uint32_t seed = 7) : dims(dims), rows(rows), ip(ip) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    centroid = unit(normal, rng, nullptr);
    for (size_t r = 0; r < rows; r++) {
      auto v = unit(normal, rng, centroid.data());
      x.insert(x.end(), v.begin(), v.end());
      ids.push_back((uint32_t)(r * 37 + rng() % 30));
    }
    query = unit(normal, rng, centroid.data());
    auto metric = ip ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2;
    quantizer = std::make_unique<faiss::IndexFlat>(dims, metric);
    quantizer->add(1, centroid.data());
    index = std::make_unique<faiss::IndexIVFRaBitQ>(quantizer.get(), dims, 1, metric, true, (uint8_t)2);
    index->is_trained = true;
    codes.resize(rows * index->code_size);
    std::vector<faiss::idx_t> listNos(rows, 0);
    index->encode_vectors((faiss::idx_t)rows, x.data(), listNos.data(), codes.data(), false);
    for (size_t r = 0; r < rows; r++) {
      VectorIndexBuilder::finishRaBitQCode(&x[r * dims], centroid.data(), &codes[r * index->code_size],
                                           (int32_t)dims, 2, metric);
    }
  }

  std::vector<float> unit(std::normal_distribution<float>& normal, std::mt19937& rng, const float* around) {
    std::vector<float> v(dims);
    float norm = 0;
    for (size_t i = 0; i < dims; i++) {
      v[i] = normal(rng) / std::sqrt((float)dims) + (around ? around[i] : 0);
      norm += v[i] * v[i];
    }
    for (float& a : v) a /= std::sqrt(norm);
    return v;
  }

  std::vector<uint8_t> pack(bool gated) const {
    std::vector<uint8_t> out;
    RaBitQ2List::pack(codes.data(), index->code_size, ids.data(), rows, dims, gated, out);
    return out;
  }
};

TEST(RaBitQ2ScorerTest, packedIdsRoundTrip) {
  std::mt19937 rng(1);
  for (size_t n : {0u, 1u, 2u, 127u, 128u, 129u, 1000u}) {
    for (uint32_t gap : {1u, 3u, 1000u, 4000000u}) {
      std::vector<uint32_t> ids;
      uint32_t id = 0;
      for (size_t i = 0; i < n; i++) ids.push_back(id += 1 + (uint32_t)(rng() % gap));
      std::vector<uint8_t> bytes;
      PackedIds::encode(ids.data(), n, bytes);
      for (size_t i = 0; i < n; i++) ASSERT_EQ(PackedIds::get(bytes.data(), n, i), ids[i]) << n << " " << gap;
    }
  }
}

TEST(RaBitQ2ScorerTest, planesAreTheFaissCodeBits) {
  List list(100, 5, true);
  ASSERT_EQ(RaBitQ2List::faissCodeSize(100), list.index->code_size);
  auto bytes = list.pack(true);
  auto view = RaBitQ2List::view(bytes.data(), list.rows, 100, true);
  for (size_t r = 0; r < list.rows; r++) {
    const uint8_t* code = &list.codes[r * list.index->code_size];
    for (size_t i = 0; i < 100; i++) {
      size_t at = r * 13 + i / 8;
      ASSERT_EQ((view.sign[at] >> (i % 8)) & 1, (code[i / 8] >> (i % 8)) & 1);
      ASSERT_EQ((view.mag[at] >> (i % 8)) & 1, (code[13 + 12 + i / 8] >> (i % 8)) & 1);
    }
    EXPECT_EQ(view.id(r), list.ids[r]);
  }
}

TEST(RaBitQ2ScorerTest, levelsMatchScalar) {
  for (size_t dims : {64u, 100u, 768u}) {
    for (bool ip : {true, false}) {
      List list(dims, 203, ip);
      auto bytes = list.pack(true);
      auto view = RaBitQ2List::view(bytes.data(), list.rows, dims, true);
      std::vector<float> expected(list.rows), actual(list.rows);
      RaBitQ2Scorer scalar(dims, ip, list.query.data(), RaBitQ2Scorer::Level::SCALAR);
      scalar.setList(list.centroid.data());
      scalar.score(view, expected.data());
      for (bool gated : {false, true}) {
        RaBitQ2TopK reference(10);
        size_t refined = scalar.search(view, 0, gated, reference);
        auto want = reference.sorted();
        for (auto level : RaBitQ2Scorer::supported()) {
          RaBitQ2Scorer scorer(dims, ip, list.query.data(), level);
          scorer.setList(list.centroid.data());
          scorer.score(view, actual.data());
          ASSERT_EQ(actual, expected) << dims << " level " << (int)level;
          RaBitQ2TopK top(10);
          EXPECT_EQ(scorer.search(view, 0, gated, top), refined);
          auto got = top.sorted();
          ASSERT_EQ(got.size(), want.size());
          for (size_t i = 0; i < got.size(); i++) {
            EXPECT_EQ(got[i].row, want[i].row);
            EXPECT_EQ(got[i].score, want[i].score);
          }
        }
      }
    }
  }
}

TEST(RaBitQ2ScorerTest, emptyListHasNoRows) {
  List list(64, 1, true);
  std::vector<uint8_t> bytes;
  RaBitQ2List::pack(nullptr, list.index->code_size, nullptr, 0, 64, true, bytes);
  RaBitQ2Scorer scorer(64, true, list.query.data());
  scorer.setList(list.centroid.data());
  RaBitQ2TopK top(10);
  EXPECT_EQ(scorer.search(RaBitQ2List::view(bytes.data(), 0, 64, true), 0, true, top), 0u);
  EXPECT_TRUE(top.sorted().empty());
}

// The int8 query is the only difference from FAISS's float multi-bit distance.
TEST(RaBitQ2ScorerTest, matchesFaissDistanceAndRanking) {
  for (bool ip : {true, false}) {
    List list(768, 2000, ip);
    auto bytes = list.pack(true);
    auto view = RaBitQ2List::view(bytes.data(), list.rows, 768, true);
    std::unique_ptr<faiss::FlatCodesDistanceComputer> faissScorer(
        list.index->rabitq.get_distance_computer(4, list.centroid.data()));
    faissScorer->set_query(list.query.data());
    std::vector<float> ours(list.rows);
    RaBitQ2Scorer scorer(768, ip, list.query.data());
    scorer.setList(list.centroid.data());
    scorer.score(view, ours.data());
    std::vector<std::pair<float, uint32_t>> theirs;
    for (size_t r = 0; r < list.rows; r++) {
      float distance = faissScorer->distance_to_code(&list.codes[r * list.index->code_size]);
      float score = ip ? distance : -distance;
      ASSERT_NEAR(ours[r], score, 2e-3f) << "row " << r << " ip " << ip;
      theirs.emplace_back(-score, (uint32_t)r);
    }
    std::sort(theirs.begin(), theirs.end());
    for (bool gated : {false, true}) {
      RaBitQ2TopK top(10);
      size_t refined = scorer.search(view, 0, gated, top);
      EXPECT_LE(refined, list.rows);
      size_t found = 0;
      for (const auto& hit : top.sorted()) {
        for (size_t i = 0; i < 10; i++) found += theirs[i].second == hit.row;
      }
      EXPECT_GE(found, 9u) << "gated " << gated << " ip " << ip;
    }
  }
}

}  // namespace
