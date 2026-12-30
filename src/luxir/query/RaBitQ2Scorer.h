// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace luxir {

// One IVF list of 2-bit RaBitQ codes with no rescore data, in sections:
//
//   sign     uint8[n * planeBytes]   bit i of a row is dimension i
//   mag      uint8[n * planeBytes]   the extra (magnitude) bit
//   gate     float[n * 3]            or_minus_c, dp_multiplier, f_error
//                                    (only in gated lists)
//   factors  float[n * 2]            f_add_ex, f_rescale_ex
//   ids      PackedIds, ascending
//
// The planes are the bytes of a FAISS 2-bit code: its sign bytes, and its
// extra-bit codes, which hold one bit per dimension. There is no rescore
// amplitude and no full-precision column.
struct RaBitQ2List {
  const uint8_t* sign = nullptr;
  const uint8_t* mag = nullptr;
  const uint8_t* gate = nullptr;  // null: ungated list
  const uint8_t* factors = nullptr;
  const uint8_t* ids = nullptr;
  size_t rows = 0;

  static constexpr size_t GATE_BYTES = 3 * sizeof(float);
  static constexpr size_t FACTOR_BYTES = 2 * sizeof(float);
  static size_t planeBytes(size_t dims) { return (dims + 7) / 8; }
  // Bytes of a FAISS 2-bit code (with f_error) for this dimension.
  static size_t faissCodeSize(size_t dims) { return 2 * planeBytes(dims) + GATE_BYTES + FACTOR_BYTES; }

  // Appends the list of `rows` FAISS codes, `codeSize` bytes apart, with their
  // strictly ascending ids.
  static void pack(const uint8_t* codes, size_t codeSize, const uint32_t* ids, size_t rows, size_t dims,
                   bool gated, std::vector<uint8_t>& out);
  // The sections of a list that pack() wrote at `data`.
  static RaBitQ2List view(const uint8_t* data, size_t rows, size_t dims, bool gated);
  uint32_t id(size_t row) const;
};

// The best `k` rows seen, by descending score. A row is (list, row in list).
class RaBitQ2TopK {
public:
  struct Hit {
    float score;
    uint32_t list, row;
  };

  explicit RaBitQ2TopK(size_t k) : k(k) { heap.reserve(k); }
  float threshold() const;
  void offer(float score, uint32_t list, uint32_t row);
  // Best first. Ends the heap: clear() before reuse.
  std::span<const Hit> sorted();
  void clear() { heap.clear(); }

private:
  size_t k;
  std::vector<Hit> heap;
};

// Scores RaBitQ2List rows against one query. The query residual to a list's
// centroid is quantized to int8, and a row's two integer dots are the sums of
// those bytes where the row's sign and magnitude bits are set. The gate reads
// only the sign plane, against the residual quantized to 4 bits (FAISS's
// default) by popcounts over its bit planes. All levels compute the same
// integers and share the float arithmetic, so their scores are equal.
//
// Scores are higher-is-better: the inner product estimate, or the negated
// squared L2 distance estimate. With the gate, a row whose 1-bit estimate plus
// its error bound does not exceed the current k-th score is skipped without
// reading its magnitude plane, as FAISS's two-stage IVF search does.
class RaBitQ2Scorer {
public:
  enum class Level { SCALAR, AVX2, AVX512, BEST };
  // Shorter lists are scored whole even when gated: building the gate's query
  // costs more than it saves there.
  static constexpr size_t GATE_MIN_ROWS = 128;
  // Levels available on this CPU, widest last. AVX512 needs VNNI and VPOPCNTDQ.
  static std::span<const Level> supported();

  RaBitQ2Scorer(size_t dims, bool innerProduct, const float* query, Level level = Level::BEST);
  void setList(const float* centroid);

  // out[i] = score of row i from both planes.
  void score(const RaBitQ2List& list, float* out) const;
  // Offers the list's rows to `top`. Returns the rows scored with both planes.
  size_t search(const RaBitQ2List& list, uint32_t listNo, bool gated, RaBitQ2TopK& top) const;

private:
  // Sums of the quantized query where a plane bit is set, for `count` planes
  // of consecutive rows.
  using Dots = void (*)(const int8_t* query, const uint8_t* planes, size_t planeBytes, size_t count, int32_t* out);

  using Gate = void (*)(const uint64_t* planes, const uint8_t* rows, size_t planeBytes, size_t count, uint32_t* dot,
                        uint32_t* bits);

  size_t dims;
  bool innerProduct;
  const float* query;
  Dots dots;
  Gate gate;
  std::vector<float> residual;
  std::vector<int8_t> quantized;    // padded with zeros to 64 dimensions
  // The gate's query, built at the first gated search of a list:
  mutable std::vector<uint8_t> quantized4;  // padded with zeros to 512 dimensions
  mutable std::vector<uint64_t> planes;     // bit planes of quantized4
  // The 1-bit product from a row's gate integers.
  mutable float gateDot = 0, gateBits = 0, gateConstant = 0;
  mutable bool gateReady = false;
  float scale = 0, quantizedSum = 0;
  float base = 0;             // <q, c>, or the squared distance to the centroid
  float queryToCentroid = 0;  // FAISS's g_error
  float queryNormSqr = 0;

  void prepareGate() const;
  float fullScore(const RaBitQ2List& list, size_t row, int32_t signDot, int32_t magDot) const;
};

}  // namespace luxir
