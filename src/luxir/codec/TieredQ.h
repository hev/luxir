// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace luxir {

// A segment owns its PCA frame. Inputs and queries are unit cosine vectors.
class TieredQ {
  struct List {
    uint32_t count;
    std::vector<uint8_t> ids, coarse, fine;
    std::vector<int16_t> bias, scale, correction;
    // A reopened image borrows its list payload instead of copying the
    // compressed corpus. int16 fields can be unaligned on disk.
    std::span<const uint8_t> payload;
  };
  std::vector<List> lists;
  std::vector<float> centers, mean, basis, sigma;
  std::vector<uint8_t> bits;
  int d = 0, rows = 0, prefix = 0, stride = 0;

  void layout();
  void train(std::span<const float> sample);
  void encode(List& list, const float* x, const float* rotated, const float* direction) const;

 public:
  using Hit = std::pair<float, uint32_t>;
  using Filter = std::function<bool(uint32_t)>;
  static std::vector<uint8_t> allocate(std::span<const float> variance, int budget);
  static TieredQ build(std::span<const float> data, int dims, int nlist, float rate);
  // The serialized bytes must outlive the returned index.
  static TieredQ read(std::span<const uint8_t> bytes);
  std::vector<uint8_t> write() const;
  int size() const { return rows; }
  int dims() const { return d; }
  int nlist() const { return (int)lists.size(); }
  std::vector<float> transform(const float* x, bool inverse = false) const;
  std::vector<Hit> search(const float* query, int k, int probes, bool gate = true, bool simd = true,
                          const Filter& accept = {}) const;
};
}  // namespace luxir
