// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "RaBitQ2Scorer.h"

#include "luxir/util/PackedIds.h"
#include <faiss/utils/distances.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define LUXIR_RABITQ2_X86
#include <immintrin.h>
#endif

namespace luxir {
namespace {

using Level = RaBitQ2Scorer::Level;

// Rows scored between threshold updates.
constexpr size_t BLOCK_ROWS = 32;

// Rows scans ahead of the hardware prefetcher, which stops at page ends and
// restarts at every list.
constexpr size_t PREFETCH_BLOCKS = 4;

// Hints the cache lines of rows [row, row + BLOCK_ROWS) of a section, where the
// section has them.
inline void prefetchRows(const uint8_t* section, size_t width, size_t row, size_t rows) {
  if (row >= rows) return;
  const uint8_t* end = section + std::min(rows, row + BLOCK_ROWS) * width;
  for (const uint8_t* p = section + row * width; p < end; p += 64) __builtin_prefetch(p);
}

// Up to 8 plane bytes from byte `at`, little endian, zero past the plane.
inline uint64_t planeWord(const uint8_t* plane, size_t planeBytes, size_t at) {
  uint64_t word = 0;
  if (at + 8 <= planeBytes) std::memcpy(&word, plane + at, 8);
  else std::memcpy(&word, plane + at, planeBytes - at);
  return word;
}

// Words of one query bit plane: whole 512-bit chunks.
inline size_t gateStride(size_t planeBytes) { return (planeBytes + 63) / 64 * 8; }

// Transposes 8 bytes and 8 bits: byte p of the result holds bit p of each input
// byte, the first byte in the lowest bit.
inline uint64_t transposeBits(uint64_t x) {
  uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
  x ^= t ^ (t << 7);
  t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
  x ^= t ^ (t << 14);
  t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
  return x ^ t ^ (t << 28);
}

void dotsScalar(const int8_t* query, const uint8_t* planes, size_t planeBytes, size_t count, int32_t* out) {
  for (size_t r = 0; r < count; r++, planes += planeBytes) {
    int32_t sum = 0;
    for (size_t at = 0; at < planeBytes; at += 8) {
      for (uint64_t word = planeWord(planes, planeBytes, at); word != 0; word &= word - 1) {
        sum += query[at * 8 + (size_t)std::countr_zero(word)];
      }
    }
    out[r] = sum;
  }
}

// The gate's integers for `count` sign planes: the sum of the 4-bit query where
// a bit is set, and the number of set bits. `planes` holds the query's four bit
// planes of GATE_WORDS(planeBytes) words each.
template <class Popcount>
inline void gateWords(const uint64_t* planes, const uint8_t* rows, size_t planeBytes,
                                                     size_t count, uint32_t* dot, uint32_t* bits, Popcount pop) {
  size_t stride = gateStride(planeBytes);
  for (size_t r = 0; r < count; r++, rows += planeBytes) {
    uint32_t d = 0, b = 0;
    for (size_t w = 0; w * 8 < planeBytes; w++) {
      uint64_t word = planeWord(rows, planeBytes, w * 8);
      b += pop(word);
      for (size_t p = 0; p < 4; p++) d += pop(word & planes[p * stride + w]) << p;
    }
    dot[r] = d;
    bits[r] = b;
  }
}

void gateScalar(const uint64_t* planes, const uint8_t* rows, size_t planeBytes, size_t count, uint32_t* dot,
                uint32_t* bits) {
  gateWords(planes, rows, planeBytes, count, dot, bits, [](uint64_t x) { return (uint32_t)std::popcount(x); });
}

#ifdef LUXIR_RABITQ2_X86

#pragma GCC push_options
#pragma GCC target("avx2,popcnt")
// Flattened, so the popcounts compile to the instruction.
__attribute__((flatten)) void gateAvx2(const uint64_t* planes, const uint8_t* rows, size_t planeBytes, size_t count,
                                       uint32_t* dot, uint32_t* bits) {
  gateWords(planes, rows, planeBytes, count, dot, bits, [](uint64_t x) { return (uint32_t)std::popcount(x); });
}
void dotsAvx2(const int8_t* query, const uint8_t* planes, size_t planeBytes, size_t count, int32_t* out) {
  // Byte i of the expanded mask tests bit i % 8 of plane byte i / 8.
  const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
  const __m256i ones = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1);
  for (size_t r = 0; r < count; r++, planes += planeBytes) {
    __m256i sum = _mm256_setzero_si256();
    for (size_t at = 0; at < planeBytes; at += 8) {
      uint64_t word = planeWord(planes, planeBytes, at);
      for (int half = 0; half < 2; half++) {
        __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)(word >> (32 * half))), pick);
        __m256i mask = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit);
        __m256i q = _mm256_loadu_si256((const __m256i*)(query + at * 8 + 32 * (size_t)half));
        __m256i pairs = _mm256_maddubs_epi16(ones, _mm256_and_si256(q, mask));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, ones16));
      }
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    out[r] = _mm_cvtsi128_si32(s);
  }
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2,avx512f,avx512bw,avx512vnni,avx512vpopcntdq")
void gateAvx512(const uint64_t* planes, const uint8_t* rows, size_t planeBytes, size_t count, uint32_t* dot,
                uint32_t* bits) {
  size_t stride = gateStride(planeBytes), chunks = (planeBytes + 63) / 64;
  size_t tail = planeBytes - (chunks - 1) * 64;
  __mmask64 lastMask = tail == 64 ? ~(uint64_t)0 : ((uint64_t)1 << tail) - 1;
  for (size_t r = 0; r < count; r++, rows += planeBytes) {
    __m512i weighted = _mm512_setzero_si512(), set = _mm512_setzero_si512();
    for (size_t c = 0; c < chunks; c++) {
      __m512i row = c + 1 < chunks ? _mm512_loadu_si512(rows + c * 64)
                                   : _mm512_maskz_loadu_epi8(lastMask, rows + c * 64);
      __m512i sum = _mm512_setzero_si512();
      for (int p = 3; p >= 0; p--) {
        __m512i plane = _mm512_loadu_si512(planes + (size_t)p * stride + c * 8);
        sum = _mm512_add_epi64(_mm512_add_epi64(sum, sum), _mm512_popcnt_epi64(_mm512_and_si512(row, plane)));
      }
      weighted = _mm512_add_epi64(weighted, sum);
      set = _mm512_add_epi64(set, _mm512_popcnt_epi64(row));
    }
    dot[r] = (uint32_t)_mm512_reduce_add_epi64(weighted);
    bits[r] = (uint32_t)_mm512_reduce_add_epi64(set);
  }
}

void dotsAvx512(const int8_t* query, const uint8_t* planes, size_t planeBytes, size_t count, int32_t* out) {
  const __m512i ones = _mm512_set1_epi8(1);
  size_t r = 0;
  // Four rows share each query load.
  for (; r + 4 <= count; r += 4, planes += 4 * planeBytes) {
    __m512i sum[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                      _mm512_setzero_si512()};
    for (size_t at = 0; at < planeBytes; at += 8) {
      __m512i q = _mm512_loadu_si512(query + at * 8);
      for (size_t k = 0; k < 4; k++) {
        __mmask64 mask = planeWord(planes + k * planeBytes, planeBytes, at);
        sum[k] = _mm512_dpbusd_epi32(sum[k], ones, _mm512_maskz_mov_epi8(mask, q));
      }
    }
    __m256i half[4];
    for (int k = 0; k < 4; k++) {
      half[k] = _mm256_add_epi32(_mm512_castsi512_si256(sum[k]), _mm512_extracti64x4_epi64(sum[k], 1));
    }
    __m256i all = _mm256_hadd_epi32(_mm256_hadd_epi32(half[0], half[1]), _mm256_hadd_epi32(half[2], half[3]));
    _mm_storeu_si128((__m128i*)(out + r),
                     _mm_add_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256(all, 1)));
  }
  for (; r < count; r++, planes += planeBytes) {
    __m512i sum = _mm512_setzero_si512();
    for (size_t at = 0; at < planeBytes; at += 8) {
      __mmask64 mask = planeWord(planes, planeBytes, at);
      sum = _mm512_dpbusd_epi32(sum, ones, _mm512_maskz_mov_epi8(mask, _mm512_loadu_si512(query + at * 8)));
    }
    out[r] = _mm512_reduce_add_epi32(sum);
  }
}
#pragma GCC pop_options
#endif

#ifdef LUXIR_RABITQ2_X86
#define LUXIR_RABITQ2_CLONES __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define LUXIR_RABITQ2_CLONES
#endif

// Writes q - c and returns its largest magnitude. Magnitudes are compared as
// bit patterns, an integer reduction that vectorizes.
LUXIR_RABITQ2_CLONES float residualize(const float* q, const float* c, size_t n, float* out) {
  uint32_t largest = 0;
  for (size_t i = 0; i < n; i++) {
    out[i] = q[i] - c[i];
    largest = std::max(largest, std::bit_cast<uint32_t>(out[i]) & 0x7fffffffu);
  }
  return std::bit_cast<float>(largest);
}

// Rounds residual * inverse (at most 127 in magnitude) half away from zero.
LUXIR_RABITQ2_CLONES int32_t quantize(const float* residual, size_t n, float inverse, int8_t* out) {
  int32_t sum = 0;
  for (size_t i = 0; i < n; i++) {
    float x = residual[i] * inverse;
    int32_t q = (int32_t)(x + std::copysign(0.5f, x));
    out[i] = (int8_t)q;
    sum += q;
  }
  return sum;
}

// Rounds (residual - low) * scale, in [0, 15], half up.
LUXIR_RABITQ2_CLONES uint32_t quantize4(const float* residual, size_t n, float low, float scale, uint8_t* out) {
  uint32_t sum = 0;
  for (size_t i = 0; i < n; i++) {
    float x = (residual[i] - low) * scale;
    x = x > 0 ? x : 0;
    x = x < 15 ? x : 15;
    uint32_t q = (uint32_t)(x + 0.5f);
    out[i] = (uint8_t)q;
    sum += q;
  }
  return sum;
}

std::vector<Level> detect() {
  std::vector<Level> levels{Level::SCALAR};
#ifdef LUXIR_RABITQ2_X86
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2")) levels.push_back(Level::AVX2);
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
      && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vpopcntdq")) {
    levels.push_back(Level::AVX512);
  }
#endif
  return levels;
}

}  // namespace

void RaBitQ2List::pack(const uint8_t* codes, size_t codeSize, const uint32_t* ids, size_t rows, size_t dims,
                       bool gated, std::vector<uint8_t>& out) {
  size_t plane = planeBytes(dims);
  auto section = [&](size_t offset, size_t bytes) {
    size_t at = out.size();
    out.resize(at + rows * bytes);
    for (size_t r = 0; r < rows; r++) std::memcpy(out.data() + at + r * bytes, codes + r * codeSize + offset, bytes);
  };
  section(0, plane);
  section(plane + GATE_BYTES, plane);
  if (gated) section(plane, GATE_BYTES);
  section(2 * plane + GATE_BYTES, FACTOR_BYTES);
  PackedIds::encode(ids, rows, out);
}

RaBitQ2List RaBitQ2List::view(const uint8_t* data, size_t rows, size_t dims, bool gated) {
  size_t plane = planeBytes(dims);
  RaBitQ2List list;
  list.rows = rows;
  list.sign = data;
  list.mag = list.sign + rows * plane;
  const uint8_t* next = list.mag + rows * plane;
  if (gated) {
    list.gate = next;
    next += rows * GATE_BYTES;
  }
  list.factors = next;
  list.ids = next + rows * FACTOR_BYTES;
  return list;
}

uint32_t RaBitQ2List::id(size_t row) const { return PackedIds::get(ids, rows, row); }

float RaBitQ2TopK::threshold() const {
  return heap.size() < k ? -std::numeric_limits<float>::infinity() : heap.front().score;
}

void RaBitQ2TopK::offer(float score, uint32_t list, uint32_t row) {
  auto worse = [](const Hit& a, const Hit& b) { return a.score > b.score; };  // min-heap
  if (heap.size() < k) {
    heap.push_back({score, list, row});
    std::push_heap(heap.begin(), heap.end(), worse);
  } else if (score > heap.front().score) {
    std::pop_heap(heap.begin(), heap.end(), worse);
    heap.back() = {score, list, row};
    std::push_heap(heap.begin(), heap.end(), worse);
  }
}

std::span<const RaBitQ2TopK::Hit> RaBitQ2TopK::sorted() {
  std::sort(heap.begin(), heap.end(), [](const Hit& a, const Hit& b) { return a.score > b.score; });
  return heap;
}

std::span<const Level> RaBitQ2Scorer::supported() {
  static const std::vector<Level> levels = detect();
  return levels;
}

RaBitQ2Scorer::RaBitQ2Scorer(size_t dims, bool innerProduct, const float* query, Level level)
    : dims(dims), innerProduct(innerProduct), query(query), dots(dotsScalar), gate(gateScalar), residual(dims),
      quantized((dims + 63) / 64 * 64), quantized4((dims + 511) / 512 * 512),
      planes(4 * gateStride(RaBitQ2List::planeBytes(dims))) {
  if (level == Level::BEST) level = supported().back();
  if (std::ranges::find(supported(), level) == supported().end()) {
    throw std::invalid_argument("RaBitQ2Scorer: unsupported kernel level");
  }
#ifdef LUXIR_RABITQ2_X86
  if (level == Level::AVX2) dots = dotsAvx2, gate = gateAvx2;
  if (level == Level::AVX512) dots = dotsAvx512, gate = gateAvx512;
#endif
  for (size_t i = 0; i < dims; i++) queryNormSqr += query[i] * query[i];
}

void RaBitQ2Scorer::setList(const float* centroid) {
  float distance = faiss::fvec_L2sqr(query, centroid, dims);
  base = innerProduct ? faiss::fvec_inner_product(query, centroid, dims) : distance;
  queryToCentroid = std::sqrt(distance);
  float largest = residualize(query, centroid, dims, residual.data());
  scale = largest / 127;
  quantizedSum = (float)quantize(residual.data(), dims, largest > 0 ? 127 / largest : 0, quantized.data());

  largestResidual = largest;
  gateReady = false;
}

// The residual's range is taken as symmetric, so no second pass finds it.
void RaBitQ2Scorer::prepareGate() const {
  float low = -largestResidual, delta = 2 * largestResidual / 15;
  uint32_t sum = quantize4(residual.data(), dims, low, delta > 0 ? 1 / delta : 0, quantized4.data());
  size_t stride = gateStride(RaBitQ2List::planeBytes(dims));
  // quantized4 is zero past dims, and every word of a plane up to there is written.
  for (size_t byte = 0; byte * 8 < dims; byte += 8) {
    uint64_t word[4] = {0, 0, 0, 0};
    for (size_t k = 0; k < 8; k++) {
      uint64_t x;
      std::memcpy(&x, quantized4.data() + (byte + k) * 8, sizeof(x));
      x = transposeBits(x);
      for (size_t p = 0; p < 4; p++, x >>= 8) word[p] |= (x & 0xff) << (k * 8);
    }
    for (size_t p = 0; p < 4; p++) planes[p * stride + byte / 8] = word[p];
  }
  gateDot = 2 * delta;
  gateBits = 2 * low;
  gateConstant = delta * (float)sum + low * (float)dims;
  gateReady = true;
}

// FAISS's multi-bit estimate: the code of a dimension is 2 * sign + mag - 1.5.
inline float RaBitQ2Scorer::fullScore(const RaBitQ2List& list, size_t row, int32_t signDot, int32_t magDot) const {
  float f[2];
  std::memcpy(f, list.factors + row * RaBitQ2List::FACTOR_BYTES, sizeof(f));
  float product = scale * ((float)(2 * signDot + magDot) - 1.5f * quantizedSum);
  float value = base + f[0] + f[1] * product;
  return innerProduct ? value : -std::max(0.0f, value);
}

void RaBitQ2Scorer::score(const RaBitQ2List& list, float* out) const {
  size_t plane = RaBitQ2List::planeBytes(dims);
  int32_t sign[BLOCK_ROWS], mag[BLOCK_ROWS];
  for (size_t begin = 0; begin < list.rows; begin += BLOCK_ROWS) {
    size_t count = std::min(BLOCK_ROWS, list.rows - begin);
    size_t ahead = begin + PREFETCH_BLOCKS * BLOCK_ROWS;
    prefetchRows(list.sign, plane, ahead, list.rows);
    prefetchRows(list.mag, plane, ahead, list.rows);
    prefetchRows(list.factors, RaBitQ2List::FACTOR_BYTES, ahead, list.rows);
    dots(quantized.data(), list.sign + begin * plane, plane, count, sign);
    dots(quantized.data(), list.mag + begin * plane, plane, count, mag);
    for (size_t i = 0; i < count; i++) out[begin + i] = fullScore(list, begin + i, sign[i], mag[i]);
  }
}

size_t RaBitQ2Scorer::search(const RaBitQ2List& list, uint32_t listNo, bool gated, RaBitQ2TopK& top) const {
  if (!gated) {
    float out[BLOCK_ROWS];
    size_t plane = RaBitQ2List::planeBytes(dims);
    RaBitQ2List block = list;
    for (size_t begin = 0; begin < list.rows; begin += BLOCK_ROWS) {
      block.rows = std::min(BLOCK_ROWS, list.rows - begin);
      block.sign = list.sign + begin * plane;
      block.mag = list.mag + begin * plane;
      block.factors = list.factors + begin * RaBitQ2List::FACTOR_BYTES;
      size_t ahead = begin + PREFETCH_BLOCKS * BLOCK_ROWS;
      prefetchRows(list.sign, plane, ahead, list.rows);
      prefetchRows(list.mag, plane, ahead, list.rows);
      prefetchRows(list.factors, RaBitQ2List::FACTOR_BYTES, ahead, list.rows);
      score(block, out);
      float threshold = top.threshold();
      for (size_t i = 0; i < block.rows; i++) {
        if (out[i] > threshold) {
          top.offer(out[i], listNo, (uint32_t)(begin + i));
          threshold = top.threshold();
        }
      }
    }
    return list.rows;
  }
  if (list.gate == nullptr) throw std::invalid_argument("RaBitQ2Scorer: list has no gate factors");
  size_t plane = RaBitQ2List::planeBytes(dims), refined = 0;
  float invSqrtDims = 1 / std::sqrt((float)dims);
  uint32_t dot[BLOCK_ROWS], bits[BLOCK_ROWS];
  if (!gateReady) prepareGate();
  for (size_t begin = 0; begin < list.rows; begin += BLOCK_ROWS) {
    size_t count = std::min(BLOCK_ROWS, list.rows - begin);
    size_t ahead = begin + PREFETCH_BLOCKS * BLOCK_ROWS;
    prefetchRows(list.sign, plane, ahead, list.rows);
    prefetchRows(list.gate, RaBitQ2List::GATE_BYTES, ahead, list.rows);
    gate(planes.data(), list.sign + begin * plane, plane, count, dot, bits);
    for (size_t i = 0; i < count; i++) {
      size_t row = begin + i;
      float f[3];  // or_minus_c, dp_multiplier, f_error
      std::memcpy(f, list.gate + row * RaBitQ2List::GATE_BYTES, sizeof(f));
      float product = (gateDot * (float)dot[i] + gateBits * (float)bits[i] - gateConstant) * invSqrtDims;
      float distance = f[0] + queryToCentroid * queryToCentroid - 2 * f[1] * product;
      float estimate = innerProduct ? -0.5f * (distance - queryNormSqr) : -distance;
      if (estimate + f[2] * queryToCentroid <= top.threshold()) continue;
      int32_t sign, mag;
      dots(quantized.data(), list.sign + row * plane, plane, 1, &sign);
      dots(quantized.data(), list.mag + row * plane, plane, 1, &mag);
      refined++;
      float value = fullScore(list, row, sign, mag);
      if (value > top.threshold()) top.offer(value, listNo, (uint32_t)row);
    }
  }
  return refined;
}

}  // namespace luxir
