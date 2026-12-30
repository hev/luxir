// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace luxir {

// Strictly ascending ids, delta coded and bit packed in blocks of BLOCK ids.
// The encoding is a directory of one uint32 end offset per block (bytes from
// the end of the directory), then per block: first id (uint32), bit width
// (uint8), and (count - 1) values of `gap - 1` packed little endian.
// The count is not stored; the list that owns the ids knows it.
struct PackedIds {
  static constexpr size_t BLOCK = 128;
  static size_t blocks(size_t n) { return (n + BLOCK - 1) / BLOCK; }

  static void encode(const uint32_t* ids, size_t n, std::vector<uint8_t>& out) {
    size_t directory = out.size(), count = blocks(n);
    out.resize(directory + count * sizeof(uint32_t));
    size_t start = out.size();
    for (size_t b = 0; b < count; b++) {
      const uint32_t* v = ids + b * BLOCK;
      size_t m = std::min(BLOCK, n - b * BLOCK);
      uint32_t any = 0;
      for (size_t i = 1; i < m; i++) {
        assert(v[i] > v[i - 1]);
        any |= v[i] - v[i - 1] - 1;
      }
      uint32_t width = (uint32_t)std::bit_width(any);
      size_t at = out.size();
      out.resize(at + 5 + ((m - 1) * width + 7) / 8);
      std::memcpy(out.data() + at, v, sizeof(uint32_t));
      out[at + 4] = (uint8_t)width;
      uint8_t* bits = out.data() + at + 5;
      for (size_t i = 1; i < m; i++) {
        uint64_t x = v[i] - v[i - 1] - 1;
        size_t pos = (i - 1) * width;
        for (uint32_t done = 0; done < width;) {
          uint32_t shift = (uint32_t)((pos + done) % 8), take = std::min(8 - shift, width - done);
          bits[(pos + done) / 8] |= (uint8_t)(((x >> done) & ((1u << take) - 1)) << shift);
          done += take;
        }
      }
      uint32_t end = (uint32_t)(out.size() - start);
      std::memcpy(out.data() + directory + b * sizeof(uint32_t), &end, sizeof(end));
    }
  }

  // Id of row `i` of `n`; reads only that row's block.
  static uint32_t get(const uint8_t* data, size_t n, size_t i) {
    assert(i < n);
    size_t b = i / BLOCK;
    uint32_t begin = 0;
    if (b != 0) std::memcpy(&begin, data + (b - 1) * sizeof(uint32_t), sizeof(begin));
    const uint8_t* block = data + blocks(n) * sizeof(uint32_t) + begin;
    uint32_t id;
    std::memcpy(&id, block, sizeof(id));
    uint32_t width = block[4];
    const uint8_t* bits = block + 5;
    for (size_t k = 0; k < i % BLOCK; k++) {
      size_t pos = k * width;
      uint64_t x = 0;
      for (uint32_t done = 0; done < width;) {
        uint32_t shift = (uint32_t)((pos + done) % 8), take = std::min(8 - shift, width - done);
        x |= (uint64_t)((bits[(pos + done) / 8] >> shift) & ((1u << take) - 1)) << done;
        done += take;
      }
      id += (uint32_t)x + 1;
    }
    return id;
  }
};

}  // namespace luxir
