// SPDX-License-Identifier: Apache-2.0
#include "TieredQ.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <cblas.h>
#include <lapacke.h>
#ifdef __x86_64__
#include <immintrin.h>
#endif

namespace luxir {
namespace {
// Shrink noisy per-list directions toward the global mean. The scorer
// adds this translation back once per probed list.
constexpr float centerWeight = .55f;

// MSE of uniform mid-rise quantizers on a standard normal, including clipping.
constexpr float error[] = {1, .3634f, .11885f, .03744f, .01154f, .0035f, .00104f, .000304f, .000088f};
constexpr float step[] = {0, 1.596f, .996f, .586f, .335f, .188f, .104f, .057f, .031f};

float dot(const float* a, const float* b, int d) { return cblas_sdot(d, a, 1, b, 1); }

// In a binary expansion of a symmetric mid-rise code each bit selects
// +/- a query weight. No lookup table and no unpacked row scratch.
float scalar(const uint8_t* code, const float* weights, int bytes) {
  float sum = 0;
  for (int i = 0; i < bytes * 8; ++i) sum += (code[i / 8] >> (i % 8)) & 1 ? weights[i] : -weights[i];
  return sum;
}
#ifdef __x86_64__
__attribute__((target("avx512f"))) float wide(const uint8_t* code, const float* w, int bytes) {
  // Four independent accumulators hide add latency on the full code.
  __m512 sums[4] = {};
  int i = 0;
  for (; i + 8 <= bytes; i += 8) {
    for (int j = 0; j < 4; ++j) {
      uint16_t mask;
      std::memcpy(&mask, code + i + j * 2, 2);
      auto v = _mm512_loadu_ps(w + i * 8 + j * 16);
      sums[j] = _mm512_add_ps(sums[j], _mm512_mask_sub_ps(v, (__mmask16)~mask, _mm512_setzero_ps(), v));
    }
  }
  auto sum = _mm512_add_ps(_mm512_add_ps(sums[0], sums[1]), _mm512_add_ps(sums[2], sums[3]));
  for (; i < bytes; i += 2) {
    uint16_t mask;
    std::memcpy(&mask, code + i, 2);
    auto v = _mm512_loadu_ps(w + i * 8);
    sum = _mm512_add_ps(sum, _mm512_mask_sub_ps(v, (__mmask16)~mask, _mm512_setzero_ps(), v));
  }
  return _mm512_reduce_add_ps(sum);
}
__attribute__((target("avx2"))) float medium(const uint8_t* code, const float* w, int bytes) {
  auto sum = _mm256_setzero_ps();
  for (int i = 0; i < bytes; ++i) {
    auto signs = _mm256_sllv_epi32(_mm256_set1_epi32(~code[i]), _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    auto v = _mm256_loadu_ps(w + i * 8);
    sum = _mm256_add_ps(sum, _mm256_xor_ps(v, _mm256_and_ps(_mm256_castsi256_ps(signs), _mm256_set1_ps(-0.f))));
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, sum);
  return std::accumulate(lanes, lanes + 8, 0.f);
}
#endif

// Per-block widths keep a single large gap local to 32 ranks.
std::vector<uint8_t> pack(const std::vector<uint32_t>& ids) {
  std::vector<uint8_t> out;
  uint32_t prev = 0;
  for (size_t i = 0; i < ids.size();) {
    size_t end = std::min(i + 32, ids.size());
    unsigned width = 1;
    for (size_t j = i; j < end; j++)
      width = std::max(width, (unsigned)std::bit_width(ids[j] - (j ? ids[j - 1] : 0)));
    out.push_back((uint8_t)width);
    uint64_t word = 0;
    unsigned shift = 0;
    while (i < end) {
      word |= (uint64_t)(ids[i] - prev) << shift;
      prev = ids[i++];
      shift += width;
      while (shift >= 8) {
        out.push_back((uint8_t)word);
        word >>= 8;
        shift -= 8;
      }
    }
    if (shift) out.push_back((uint8_t)word);
  }
  return out;
}

void check(bool ok) {
  if (!ok) throw std::runtime_error("invalid TieredQ data");
}

void unpack(std::span<const uint8_t> data, std::span<uint32_t> out, int rows) {
  uint64_t id = 0;
  for (size_t i = 0; i < out.size();) {
    check(!data.empty());
    unsigned width = data.front();
    data = data.subspan(1);
    size_t end = std::min(i + 32, out.size());
    check(width && width <= 32 && data.size() >= ((end - i) * width + 7) / 8);
    uint64_t word = 0;
    unsigned shift = 0;
    while (i < end) {
      while (shift < width) {
        word |= (uint64_t)data.front() << shift;
        data = data.subspan(1);
        shift += 8;
      }
      id += word & ((1ULL << width) - 1);
      check(id < (uint32_t)rows);
      out[i++] = (uint32_t)id;
      shift -= width;
      word >>= width;
    }
  }
  check(data.empty());
}

void product(const float* x, const float* y, float* z, int n, int m, int d) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, m, d, 1, x, d, y, d, 0, z, m);
}
}  // namespace

std::vector<uint8_t> TieredQ::allocate(std::span<const float> variance, int budget) {
  std::vector<uint8_t> result(variance.size());
  std::priority_queue<std::pair<float, size_t>> gains;
  auto offer = [&](size_t i) {
    int b = result[i];
    if (b < 8) gains.emplace(variance[i] * (error[b] - error[b + 1]), variance.size() - 1 - i);
  };
  for (size_t i = 0; i < variance.size(); i++) offer(i);
  while (budget-- > 0 && !gains.empty()) {
    auto i = variance.size() - 1 - gains.top().second;
    gains.pop();
    ++result[i];
    offer(i);
  }
  return result;
}

void TieredQ::layout() {
  int total = std::accumulate(bits.begin(), bits.end(), 0);
  prefix = 0;
  while (prefix < std::min(d, 256) && bits[prefix]) ++prefix;
  prefix = prefix / 16 * 16;
  stride = (total + 15) / 16 * 2;
}

void TieredQ::train(std::span<const float> sample) {
  int n = (int)(sample.size() / d);
  mean.resize(d);
  std::vector<float> x(sample.begin(), sample.end());
  for (size_t i = 0; i < x.size(); ++i) mean[i % d] += x[i];
  for (float& v : mean) v /= (float)n;
  for (size_t i = 0; i < x.size(); ++i) x[i] -= mean[i % d];
  basis.resize(d * d);
  sigma.resize(d);
  cblas_ssyrk(CblasColMajor, CblasUpper, CblasNoTrans, d, n, 1.f / n, x.data(), d, 0, basis.data(), d);
  check(LAPACKE_ssyevd(LAPACK_COL_MAJOR, 'V', 'U', d, basis.data(), d, sigma.data()) == 0);
  // LAPACK returns columns in ascending order. Store PCs as descending rows.
  std::reverse(sigma.begin(), sigma.end());
  for (int i = 0; i < d / 2; ++i)
    std::swap_ranges(basis.data() + i * d, basis.data() + (i + 1) * d, basis.data() + (d - i - 1) * d);
  for (float& v : sigma) v = std::max(v, 1.e-14f);
}

std::vector<float> TieredQ::transform(const float* x, bool inverse) const {
  std::vector<float> y(d), tmp(x, x + d);
  if (!inverse)
    for (int i = 0; i < d; i++) tmp[i] -= mean[i];
  cblas_sgemv(CblasRowMajor, inverse ? CblasTrans : CblasNoTrans, d, d, 1, basis.data(), d, tmp.data(), 1, 0,
              y.data(), 1);
  if (inverse)
    for (int i = 0; i < d; i++) y[i] += mean[i];
  return y;
}

void TieredQ::encode(List& list, const float* x, const float* rotated, const float* direction) const {
  size_t start = list.fine.size(), base = list.coarse.size();
  list.coarse.resize(base + prefix / 8);
  list.fine.resize(start + stride - prefix / 8);
  // Choose a step multiplier per row by maximizing cosine in the PCA frame.
  float stretch = 1, best = -1;
  for (float a : {.55f, .7f, .85f, 1.f, 1.2f, 1.45f, 1.8f}) {
    float xy = 0, yy = 0;
    for (int i = 0; i < d && bits[i]; i++) {
      int b = bits[i];
      float delta = sigma[i] * step[b];
      float xabs = std::abs(rotated[i]);
      float y = delta * (.5f + std::min(std::floor(xabs / (delta * a)), (float)((1 << (b - 1)) - 1)));
      xy += xabs * y;
      yy += y * y;
    }
    if (xy * xy > best * yy) {
      best = xy * xy / yy;
      stretch = a;
    }
  }
  int pos = 0;
  float projection = 0;
  float sq = 0, exact = dot(rotated, rotated, d);
  for (int i = 0; i < d && bits[i]; i++) {
    int b = bits[i], half = 1 << (b - 1);
    int code = (int)std::clamp(std::floor(rotated[i] / (sigma[i] * step[b] * stretch)) + half, 0.f,
                               (float)(2 * half - 1));
    float y = (code - half + .5f) * sigma[i] * step[b];
    sq += y * y;
    projection += y * direction[i];
    if (i < prefix) {
      list.coarse[base + i / 8] |= (uint8_t)((code >= half) << (i % 8));
      code &= half - 1;
      --b;
    }
    if (!b) continue;
    list.fine[start + pos / 8] |= (uint8_t)(code << (pos % 8));
    if (pos % 8 + b > 8) list.fine[start + pos / 8 + 1] |= (uint8_t)(code >> (8 - pos % 8));
    pos += b;
  }
  // q.x = (q-m).(x-m) + m.x + (q-m).m. Preserve the mean projection
  // separately so its error does not dominate the centered dot product.
  list.scale.push_back((int16_t)std::round(std::min(3.999f, std::sqrt(exact / std::max(sq, 1.e-20f))) * 8192));
  // Preserve the component of the reconstruction error along the list
  // direction. Nearby queries are disproportionately aligned with it.
  float diff = dot(rotated, direction, d) - (list.scale.back() / 8192.f) * projection;
  float correction = diff / std::max(dot(direction, direction, d), 1.e-6f);
  list.correction.push_back((int16_t)std::round(std::clamp(correction, -1.f, 1.f) * 32767));
  list.bias.push_back((int16_t)std::round(std::clamp(dot(mean.data(), x, d), -1.f, 1.f) * 32767));
}

TieredQ TieredQ::build(std::span<const float> data, int dims, int nlist, float rate) {
  check(dims > 0 && dims <= 4096 && data.size() % dims == 0 && data.size() / dims <= INT32_MAX && nlist > 0 &&
        nlist <= 65536 && rate > 0 && rate <= 8);
  TieredQ t;
  int d = t.d = dims;
  int n = t.rows = (int)(data.size() / d);
  int m = std::min(nlist, n);
  check(m > 0);
  t.lists.resize(m);
  t.centers.resize(m * d);
  for (int i = 0; i < m; i++) std::copy_n(data.data() + ((int64_t)i * n / m) * d, d, t.centers.data() + i * d);
  constexpr int block = 1024;
  std::vector<float> scores(block * m), tmp(block * d), rotated(block * d);
  std::vector<std::vector<uint32_t>> ids(m);
  // One PCA frame for the segment, fitted to the residuals after IVF
  // training. Sample a prefix to bound the covariance workspace.
  for (int iter = 0; iter <= 8; iter++) {
    bool last = iter == 8;
    int limit = last ? n : std::min(n, 50000);
    if (last) {
      int sample = std::min(n, 100000);
      std::vector<float> residuals((size_t)sample * d), mean(d);
      for (int first = 0; first < sample; first += block) {
        int count = std::min(sample - first, block);
        auto x = data.data() + (size_t)first * d;
        product(x, t.centers.data(), scores.data(), count, m, d);
        for (int i = 0; i < count; i++) {
          auto s = scores.data() + i * m;
          int j = (int)(std::max_element(s, s + m) - s);
          for (int k = 0; k < d; k++) {
            mean[k] += x[i * d + k];
            residuals[(size_t)(first + i) * d + k] = x[i * d + k] - centerWeight * t.centers[j * d + k];
          }
        }
      }
      t.train(residuals);
      for (int k = 0; k < d; k++) t.mean[k] = mean[k] / sample;
      // Weight reconstruction error by the typical query magnitude along each PC.
      auto importance = t.sigma;
      for (auto& v : importance) v *= std::sqrt(v);
      t.bits = allocate(importance, std::max(1, (int)std::round(d * rate)));
      for (float& v : t.sigma) v = std::sqrt(v);
      // Mix equal-rate neighboring PCs to spread occasional outliers.
      for (int begin = 0; begin < d;) {
        int end = begin + 1;
        while (end < d && t.bits[end] == t.bits[begin]) ++end;
        for (int a = begin; a < end;) {
          int len = std::min((int)std::bit_floor((unsigned)(end - a)), 64);
          float* group = t.basis.data() + a * d;
          float rms = std::sqrt(dot(t.sigma.data() + a, t.sigma.data() + a, len) / len);
          for (int i = 0; i < len; i++) t.sigma[a + i] = rms;
          for (int h = 1; h < len; h *= 2) {
            for (int i = 0; i < len; i += 2 * h) {
              for (int k = i * d; k < (i + h) * d; ++k) {
                float x = group[k], y = group[k + h * d];
                group[k] = (x + y) * .70710678f;
                group[k + h * d] = (x - y) * .70710678f;
              }
            }
          }
          a += len;
        }
        begin = end;
      }
      t.layout();
    }
    std::vector<float> directions(m * d);
    if (last)
      for (int j = 0; j < m; ++j) {
        auto u = t.transform(t.centers.data() + j * d);
        std::copy(u.begin(), u.end(), directions.data() + j * d);
      }
    std::vector<float> next(m * d);
    for (int64_t first = 0; first < limit; first += block) {
      int count = (int)std::min<int64_t>(limit - first, block);
      auto x = data.data() + first * d;
      product(x, t.centers.data(), scores.data(), count, m, d);
      int assignments[block];
      for (int i = 0; i < count; i++) {
        auto s = scores.data() + i * m;
        int j = (int)(std::max_element(s, s + m) - s);
        if (last) {
          assignments[i] = j;
          for (int k = 0; k < d; ++k)
            tmp[i * d + k] = x[i * d + k] - (1 - centerWeight) * t.mean[k] - centerWeight * t.centers[j * d + k];
        } else {
          for (int k = 0; k < d; k++) next[j * d + k] += x[i * d + k];
        }
      }
      if (last) {
        product(tmp.data(), t.basis.data(), rotated.data(), count, d, d);
        for (int i = 0; i < count; ++i) {
          int j = assignments[i];
          ids[j].push_back((uint32_t)(first + i));
          t.encode(t.lists[j], x + i * d, rotated.data() + i * d, directions.data() + j * d);
        }
      }
    }
    if (!last)
      for (int j = 0; j < m; j++) {
        auto p = next.data() + j * d;
        float norm = std::sqrt(dot(p, p, d));
        if (norm > 0)
          for (int k = 0; k < d; k++) t.centers[j * d + k] = p[k] / norm;
      }
  }
  for (int j = 0; j < m; j++) {
    t.lists[j].count = (uint32_t)ids[j].size();
    t.lists[j].ids = pack(ids[j]);
  }
  return t;
}

std::vector<TieredQ::Hit> TieredQ::search(const float* query, int k, int probes, bool gate, bool simd,
                                          const Filter& accept) const {
  check(k > 0 && rows > 0);
  probes = std::clamp(probes, 1, nlist());
  auto kernel = scalar;
#ifdef __x86_64__
  if (simd && __builtin_cpu_supports("avx512f"))
    kernel = wide;
  else if (simd && __builtin_cpu_supports("avx2"))
    kernel = medium;
#else
  (void)simd;
#endif
  std::vector<std::pair<float, int>> order;
  for (int j = 0; j < nlist(); j++) order.emplace_back(dot(query, centers.data() + j * d, d), j);
  std::partial_sort(order.begin(), order.begin() + probes, order.end(), std::greater<>());
  auto q = transform(query);
  float offset = dot(mean.data(), query, d) - dot(mean.data(), mean.data(), d);
  std::vector<float> w(stride * 8), sketch(prefix);
  int pos = prefix;
  float residual = 0;
  for (int i = 0; i < d && bits[i]; i++) {
    int b = bits[i];
    float s = q[i] * sigma[i];
    float weight = s * step[b] * .5f;
    // Conditional mean given sign is +/-sqrt(2/pi) sigma. Estimate
    // the variance still unexplained after observing the sign plane.
    residual += s * s * std::max(0.f, (i < prefix ? error[1] : 1.f) - error[b]);
    if (i < prefix) {
      sketch[i] = s * .798f;
      w[i] = weight * (1 << --b);
    }
    for (int bit = 0; bit < b; bit++) w[pos++] = weight * (1 << bit);
  }
  float margin = 5.f * std::sqrt(residual);
  auto better = [](Hit a, Hit b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
  std::vector<Hit> heap;
  std::vector<uint32_t> ids;
  int head = prefix / 8;
  for (int j = 0; j < probes; j++) {
    const List& list = lists[order[j].second];
    ids.resize(list.count);
    float along = order[j].first - dot(mean.data(), centers.data() + d * order[j].second, d) - offset;
    float listOffset = offset + centerWeight * along;
    size_t n = list.count;
    if (!n) continue;
    auto payload = list.payload;
    size_t idBytes = payload.empty() ? list.ids.size() : payload.size() - n * (stride + 6);
    unpack(payload.empty() ? std::span<const uint8_t>(list.ids) : payload.first(idBytes), ids, rows);
    const uint8_t* coarse = payload.empty() ? list.coarse.data() : payload.data() + idBytes + 6 * n;
    const uint8_t* fine = payload.empty() ? list.fine.data() : coarse + n * head;
    auto factor = [&](const std::vector<int16_t>& values, size_t row, size_t offset) {
      if (payload.empty()) return values[row];
      int16_t value;
      std::memcpy(&value, payload.data() + idBytes + 2 * (offset + row), 2);
      return value;
    };
    for (uint32_t r = 0; r < list.count; ++r) {
      if (accept && !accept(ids[r])) continue;
      float base = listOffset + factor(list.bias, r, 0) * (1.f / 32767);
      base += along * factor(list.correction, r, 2 * n) / 32767.f;
      float score = 0;
      float scale = factor(list.scale, r, n) * (1.f / 8192);
      if (head) {
        auto p = coarse + r * (size_t)head;
        if (gate && (int)heap.size() == k &&
            base + scale * (1.4f * kernel(p, sketch.data(), head) + margin) < heap.front().first)
          continue;
        score += kernel(p, w.data(), head);
      }
      if (stride > head) score += kernel(fine + r * (size_t)(stride - head), w.data() + prefix, stride - head);
      Hit hit{base + scale * score, ids[r]};
      if ((int)heap.size() == k) {
        if (!better(hit, heap.front())) continue;
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.pop_back();
      }
      heap.push_back(hit);
      std::push_heap(heap.begin(), heap.end(), better);
    }
  }
  std::sort_heap(heap.begin(), heap.end(), better);
  return heap;
}

std::vector<uint8_t> TieredQ::write() const {
  std::vector<uint8_t> out;
  auto put = [&](const auto& v) {
    if (v.empty()) return;
    auto p = (const uint8_t*)v.data();
    out.insert(out.end(), p, p + v.size() * sizeof(v[0]));
  };
  put(std::array<uint32_t, 4>{0x315154, (uint32_t)d, (uint32_t)rows, (uint32_t)nlist()});
  put(mean);
  put(basis);
  put(sigma);
  put(bits);
  put(centers);
  for (const List& l : lists) {
    if (!l.payload.empty()) {
      put(std::array<uint32_t, 2>{l.count, (uint32_t)(l.payload.size() - (size_t)l.count * (stride + 6))});
      put(l.payload);
      continue;
    }
    put(std::array<uint32_t, 2>{l.count, (uint32_t)l.ids.size()});
    put(l.ids);
    put(l.bias);
    put(l.scale);
    put(l.correction);
    put(l.coarse);
    put(l.fine);
  }
  return out;
}

TieredQ TieredQ::read(std::span<const uint8_t> bytes) {
  TieredQ t;
  auto get = [&](auto& v, size_t n) {
    check(n <= bytes.size() / sizeof(v[0]));
    v.resize(n);
    if (n) std::memcpy(v.data(), bytes.data(), n * sizeof(v[0]));
    bytes = bytes.subspan(n * sizeof(v[0]));
  };
  std::vector<uint32_t> header;
  get(header, 4);
  int d = t.d = (int)header[1], m = (int)header[3];
  t.rows = (int)header[2];
  check(header[0] == 0x315154 && d > 0 && d <= 4096 && m > 0 && m <= 65536 && m <= t.rows);
  get(t.mean, d);
  get(t.basis, d * d);
  get(t.sigma, d);
  get(t.bits, d);
  check(t.bits.front() > 0);
  for (auto b : t.bits) check(b <= 8);
  check(std::is_sorted(t.bits.begin(), t.bits.end(), std::greater<>()));
  t.layout();
  get(t.centers, d * m);
  for (const auto* values : {&t.mean, &t.basis, &t.sigma, &t.centers})
    for (float v : *values) check(std::isfinite(v));
  t.lists.resize(m);
  size_t left = t.rows;
  for (List& l : t.lists) {
    get(header, 2);
    size_t n = l.count = header[0];
    check(n <= left);
    left -= n;
    size_t length = header[1] + n * (t.stride + 6);
    check(length <= bytes.size() && header[1] <= n * 5);
    l.payload = bytes.first(length);
    bytes = bytes.subspan(length);
  }
  check(!left && bytes.size() < (size_t)t.rows);
  return t;
}
}  // namespace luxir
