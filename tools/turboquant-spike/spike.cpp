// TurboQuant / Matryoshka / bitpacked-id compression spike.
//
// Uses Luxir's VectorRotation (FHT_KAC, Luxir's RaBitQ seed) and, for the
// RaBitQ baseline, FAISS's RaBitQ encoder as Luxir drives it plus Luxir's
// RaBitQScorer. All methods share one IVF per dimension (nlist = sqrt(N),
// spherical k-means in rotated space). See README.md.
//
// usage: spike DATA_DIR ROWS [THREADS [gate-only]]  (DATA_DIR as written by prep.py)

#include "luxir/query/RaBitQScorer.h"
#include "luxir/util/VectorRotation.h"

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/impl/ProductQuantizer.h>
#include <faiss/impl/RaBitQUtils.h>

#include <immintrin.h>
#include <omp.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using luxir::RaBitQScorer;
using luxir::VectorRotation;

static constexpr int FULL = 768;
static constexpr int GT_K = 100;
static constexpr int RESCORE_K = 100;
static constexpr uint64_t ROTATION_SEED = 0x5ab17;  // VectorIndexBuilder::RABITQ_ROTATION_SEED
static constexpr uint64_t QJL_SEED = 0x71ab3;
static constexpr int QUERY_BITS = 4;  // VectorAnnConfig::DEFAULT_RABITQ_QUERY_BITS
static int THREADS = 8;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T>
static std::vector<T> readFile(const std::string& path, size_t n) {
  std::vector<T> v(n);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f || std::fread(v.data(), sizeof(T), n, f) != n) {
    std::fprintf(stderr, "short read: %s\n", path.c_str());
    std::exit(1);
  }
  std::fclose(f);
  return v;
}

template <class Fn>
static void parallel(int threads, size_t n, size_t grain, Fn fn) {
  std::atomic<size_t> next{0};
  auto run = [&](int t) {
    for (size_t b; (b = next.fetch_add(grain)) < n;) fn(t, b, std::min(n, b + grain));
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; t++) pool.emplace_back(run, t);
  run(0);
  for (auto& t : pool) t.join();
}

static float dotF(const float* a, const float* b, int d) {
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 32 <= d; i += 32) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
  }
  if (i < d) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
  return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

static void normalize(float* v, int d) {
  float n = std::sqrt(dotF(v, v, d));
  if (n > 0) for (int i = 0; i < d; i++) v[i] /= n;
}

// ---------------------------------------------------------------- top-k

struct Hit { float score; uint32_t id; };
struct TopK {
  Hit h[RESCORE_K];
  int n = 0;
  static bool cmp(const Hit& a, const Hit& b) { return a.score > b.score; }  // min-heap
  float threshold() const { return n < RESCORE_K ? -INFINITY : h[0].score; }
  void offer(float s, uint32_t id) {
    if (n < RESCORE_K) {
      h[n++] = {s, id};
      std::push_heap(h, h + n, cmp);
    } else if (s > h[0].score) {
      std::pop_heap(h, h + n, cmp);
      h[n - 1] = {s, id};
      std::push_heap(h, h + n, cmp);
    }
  }
  void sortDesc() { std::sort(h, h + n, cmp); }
};

static double recall10(const Hit* h, int n, const int32_t* gt) {
  int c = 0;
  for (int i = 0; i < std::min(n, 10); i++)
    for (int j = 0; j < 10; j++)
      if ((int32_t)h[i].id == gt[j]) { c++; break; }
  return c / 10.0;
}

// ---------------------------------------------------------------- data

struct Data {
  size_t n, nq;
  std::vector<float> corpus, queries;  // normalized 768-d, unrotated
  std::vector<int32_t> gt;
};

// Sliced to d, normalized and rotated: what every method encodes, plus its IVF.
struct Space {
  int d;
  size_t n, nq;
  int nlist;
  std::vector<float> x;          // list order
  std::vector<float> q;
  std::vector<float> centroids;  // nlist x d
  std::vector<uint32_t> ids;     // list order, ascending within each list
  std::vector<size_t> begin;     // nlist + 1
  std::vector<int32_t> probes;   // nq x nlist, best first
  double rotateSecs, trainSecs, assignSecs;
  double idBytes;                // delta-bitpacked bytes per vector
};

// Frame-of-reference delta blocks of 128 ids: 4 B first id, 1 B width, packed gaps.
static size_t packedIdBytes(const uint32_t* ids, size_t n) {
  size_t bytes = 0;
  for (size_t b = 0; b < n; b += 128) {
    size_t e = std::min(n, b + 128);
    uint32_t width = 0;
    for (size_t i = b + 1; i < e; i++) width |= ids[i] - ids[i - 1] - 1;
    int bits = width ? 32 - __builtin_clz(width) : 0;
    bytes += 4 + 1 + ((e - b - 1) * bits + 7) / 8;
  }
  return bytes;
}

static Space buildSpace(const Data& data, int d) {
  Space s;
  s.d = d; s.n = data.n; s.nq = data.nq;
  s.nlist = (int)std::lround(std::sqrt((double)data.n));
  VectorRotation rot(VectorRotation::FHT_KAC, d, ROTATION_SEED);
  std::vector<float> x(s.n * d);
  s.q.resize(s.nq * d);
  double t0 = now();
  auto prepare = [&](const float* src, float* dst, size_t n) {
    parallel(THREADS, n, 4096, [&](int, size_t b, size_t e) {
      std::vector<float> tmp(d);
      for (size_t i = b; i < e; i++) {
        std::copy_n(src + i * FULL, d, tmp.data());
        normalize(tmp.data(), d);
        rot.apply(tmp.data(), dst + i * d);
      }
    });
  };
  prepare(data.corpus.data(), x.data(), s.n);
  s.rotateSecs = now() - t0;
  prepare(data.queries.data(), s.q.data(), s.nq);

  t0 = now();
  omp_set_num_threads(THREADS);
  faiss::ClusteringParameters cp;
  cp.niter = 10;
  cp.spherical = true;
  cp.max_points_per_centroid = 100;  // VectorIndexBuilder::ivfTrainingPointsPerCentroid
  cp.seed = 1234;
  faiss::Clustering km(d, s.nlist, cp);
  faiss::IndexFlatIP quantizer(d);
  km.train(s.n, x.data(), quantizer);
  s.trainSecs = now() - t0;
  s.centroids.assign(quantizer.get_xb(), quantizer.get_xb() + (size_t)s.nlist * d);

  t0 = now();
  std::vector<float> dist(s.n);
  std::vector<faiss::idx_t> assign(s.n);
  quantizer.search(s.n, x.data(), 1, dist.data(), assign.data());
  s.assignSecs = now() - t0;

  s.begin.assign(s.nlist + 1, 0);
  for (auto a : assign) s.begin[a + 1]++;
  for (int l = 0; l < s.nlist; l++) s.begin[l + 1] += s.begin[l];
  s.ids.resize(s.n);
  std::vector<size_t> at(s.begin.begin(), s.begin.end() - 1);
  for (size_t i = 0; i < s.n; i++) s.ids[at[assign[i]]++] = (uint32_t)i;
  s.x.resize(s.n * d);
  parallel(THREADS, s.n, 4096, [&](int, size_t b, size_t e) {
    for (size_t i = b; i < e; i++) std::copy_n(&x[(size_t)s.ids[i] * d], d, &s.x[i * d]);
  });
  size_t packed = 0;
  for (int l = 0; l < s.nlist; l++) packed += packedIdBytes(&s.ids[s.begin[l]], s.begin[l + 1] - s.begin[l]);
  s.idBytes = (double)packed / s.n;

  s.probes.resize(s.nq * s.nlist);
  parallel(THREADS, s.nq, 16, [&](int, size_t b, size_t e) {
    std::vector<std::pair<float, int>> order(s.nlist);
    for (size_t i = b; i < e; i++) {
      for (int l = 0; l < s.nlist; l++) order[l] = {-dotF(&s.q[i * d], &s.centroids[(size_t)l * d], d), l};
      std::sort(order.begin(), order.end());
      for (int l = 0; l < s.nlist; l++) s.probes[i * s.nlist + l] = order[l].second;
    }
  });
  return s;
}

// ---------------------------------------------------------------- methods

// One query's scan state; setList then score rows [b, e) of the list-ordered codes.
struct Scanner {
  virtual ~Scanner() = default;
  virtual void setQuery(const float* q) = 0;
  virtual void setList(int list) = 0;
  virtual void score(size_t b, size_t e, float* out) = 0;
};

struct Method {
  std::string name;
  double codeBytes = 0, metaBytes = 0;  // per vector
  double encodeSecs = 0;
  virtual ~Method() = default;
  virtual std::unique_ptr<Scanner> scanner() const = 0;
};

// Exact FP32 in the sliced space: the Matryoshka ceiling.
struct FlatMethod : Method {
  const Space& s;
  explicit FlatMethod(const Space& s) : s(s) { name = "FP32"; codeBytes = 4.0 * s.d; }
  struct Scan : Scanner {
    const Space& s;
    const float* q = nullptr;
    explicit Scan(const Space& s) : s(s) {}
    void setQuery(const float* v) override { q = v; }
    void setList(int) override {}
    void score(size_t b, size_t e, float* out) override {
      for (size_t i = b; i < e; i++) out[i - b] = dotF(q, &s.x[i * s.d], s.d);
    }
  };
  std::unique_ptr<Scanner> scanner() const override { return std::make_unique<Scan>(s); }
};

// Luxir's IVF+RaBitQ: FAISS encodes, the sign factors are rewritten as in
// VectorIndexBuilder::finishRaBitQCode, 1-bit lists use RaBitQScorer and
// multi-bit lists use FAISS's distance computer.
struct RaBitQMethod : Method {
  const Space& s;
  int bits;
  std::unique_ptr<faiss::IndexFlatIP> quantizer;
  std::unique_ptr<faiss::IndexIVFRaBitQ> index;
  std::vector<uint8_t> codes;
  size_t codeSize;

  RaBitQMethod(const Space& s, int bits) : s(s), bits(bits) {
    name = "RaBitQ" + std::to_string(bits);
    quantizer = std::make_unique<faiss::IndexFlatIP>(s.d);
    quantizer->add(s.nlist, s.centroids.data());
    index = std::make_unique<faiss::IndexIVFRaBitQ>(quantizer.get(), s.d, s.nlist,
                                                    faiss::METRIC_INNER_PRODUCT, true, (uint8_t)bits);
    index->is_trained = true;
    codeSize = index->code_size;
    codes.resize(s.n * codeSize);
    size_t signBytes = (s.d + 7) / 8;
    codeBytes = (double)(codeSize - factorBytes());
    // Luxir also keeps one float amplitude per row for bounded rescoring.
    metaBytes = factorBytes() + 4;
    double t0 = now();
    omp_set_num_threads(1);
    parallel(THREADS, s.nlist, 1, [&](int, size_t lb, size_t le) {
      for (size_t l = lb; l < le; l++) {
        size_t b = s.begin[l], count = s.begin[l + 1] - b;
        if (count == 0) continue;
        std::vector<faiss::idx_t> listNos(count, (faiss::idx_t)l);
        index->encode_vectors(count, &s.x[b * s.d], listNos.data(), &codes[b * codeSize], false);
        for (size_t row = 0; row < count; row++) {
          const float* x = &s.x[(b + row) * s.d];
          const float* c = &s.centroids[l * s.d];
          double norm2 = 0, absSum = 0;
          for (int i = 0; i < s.d; i++) {
            double r = (double)x[i] - c[i];
            norm2 += r * r;
            absSum += std::abs(r);
          }
          uint8_t* factors = &codes[(b + row) * codeSize] + signBytes;
          float multiplier = absSum > 0 ? (float)(norm2 * std::sqrt((double)s.d) / absSum) : 0;
          std::memcpy(factors + offsetof(faiss::rabitq_utils::SignBitFactors, dp_multiplier),
                      &multiplier, sizeof(multiplier));
        }
      }
    });
    encodeSecs = now() - t0;
  }
  size_t factorBytes() const {
    return bits == 1 ? sizeof(faiss::rabitq_utils::SignBitFactors)
                     : sizeof(faiss::rabitq_utils::SignBitFactorsWithError) + sizeof(faiss::rabitq_utils::ExtraBitsFactors);
  }

  struct Scan : Scanner {
    const RaBitQMethod& m;
    const float* q = nullptr;
    std::unique_ptr<RaBitQScorer> one;
    std::unique_ptr<faiss::FlatCodesDistanceComputer> dc;
    explicit Scan(const RaBitQMethod& m) : m(m) {}
    void setQuery(const float* v) override {
      q = v;
      if (m.bits == 1) one = std::make_unique<RaBitQScorer>(m.s.d, QUERY_BITS, true, q);
    }
    void setList(int l) override {
      const float* c = &m.s.centroids[(size_t)l * m.s.d];
      if (m.bits == 1) {
        one->setList(c, RaBitQScorer::ROW_KERNEL);
      } else {
        dc.reset(m.index->rabitq.get_distance_computer(QUERY_BITS, c));
        dc->set_query(q);
      }
    }
    void score(size_t b, size_t e, float* out) override {
      const uint8_t* code = &m.codes[b * m.codeSize];
      if (m.bits == 1) one->score(code, m.codeSize, e - b, out);
      else for (size_t i = 0; i < e - b; i++) out[i] = dc->distance_to_code(code + i * m.codeSize);
    }
  };
  std::unique_ptr<Scanner> scanner() const override { return std::make_unique<Scan>(*this); }
};

// Lloyd-Max levels for N(0,1) with 2^bits cells.
static std::vector<float> lloydMax(int bits) {
  int k = 1 << bits;
  std::vector<double> level(k), edge(k + 1);
  for (int i = 0; i < k; i++) level[i] = -2.5 + 5.0 * (i + 0.5) / k;
  auto pdf = [](double x) { return std::isinf(x) ? 0.0 : std::exp(-x * x / 2) / std::sqrt(2 * M_PI); };
  auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
  for (int it = 0; it < 5000; it++) {
    edge[0] = -INFINITY;
    edge[k] = INFINITY;
    for (int i = 1; i < k; i++) edge[i] = (level[i - 1] + level[i]) / 2;
    for (int i = 0; i < k; i++) level[i] = (pdf(edge[i]) - pdf(edge[i + 1])) / (cdf(edge[i + 1]) - cdf(edge[i]));
  }
  return std::vector<float>(level.begin(), level.end());
}

// 16 codes of `bits` bits each (2 * bits bytes, little endian) to their levels.
struct Unpacker {
  int bits;
  __m512i shifts, mask;
  __m512 table;
  Unpacker(int bits, const std::vector<float>& levels) : bits(bits) {
    alignas(64) int32_t sh[16];
    alignas(64) float t[16] = {};
    for (int i = 0; i < 16; i++) sh[i] = (i % 8) * bits;
    for (size_t i = 0; i < levels.size(); i++) t[i] = levels[i];
    shifts = _mm512_load_si512(sh);
    mask = _mm512_set1_epi32((1 << bits) - 1);
    table = _mm512_load_ps(t);
  }
  template <int B>
  __m512 get(const uint8_t* p) const {
    uint32_t w0 = 0, w1 = 0;
    std::memcpy(&w0, p, B);
    std::memcpy(&w1, p + B, B);
    __m512i w = _mm512_mask_set1_epi32(_mm512_set1_epi32((int)w0), (__mmask16)0xff00, (int)w1);
    __m512i idx = _mm512_and_si512(_mm512_srlv_epi32(w, shifts), mask);
    return _mm512_permutexvar_ps(idx, table);
  }
  template <int B>
  float dotB(const float* q, const uint8_t* code, int dims) const {
    __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= dims; i += 32) {
      a = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), get<B>(code + i / 8 * B), a);
      b = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16), get<B>(code + (i + 16) / 8 * B), b);
    }
    if (i < dims) a = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), get<B>(code + i / 8 * B), a);
    return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
  }
  float dot(const float* q, const uint8_t* code, int dims) const {
    switch (bits) {
      case 1: return dotB<1>(q, code, dims);
      case 2: return dotB<2>(q, code, dims);
      case 3: return dotB<3>(q, code, dims);
      default: return dotB<4>(q, code, dims);
    }
  }
};

// TurboQuant scalar codes. lowBits covers dims [0, split), highBits the rest
// (they differ only for 2.5 bits: rotated coordinates are exchangeable).
// residual: quantize x - centroid with one log-quantized scale byte per row.
// qjl: 0 none, 1 with a shared residual norm, 2 with one norm byte per row.
struct TQMethod : Method {
  const Space& s;
  int lowBits, highBits, split, qjl;
  bool residual, unbiased;
  size_t lowBytes, highBytes, rowBytes, qjlBytes;
  std::vector<uint8_t> codes, qjlCodes, scale;
  std::vector<float> lowLevels, highLevels;  // for unit-variance coordinates
  VectorRotation qjlRot;
  float sharedNorm = 0;
  float logMin = 0, logStep = 1;    // residual scale codec
  std::vector<uint8_t> qjlNorm;
  float normMin = 0, normStep = 1;

  TQMethod(const Space& s, std::string label, int lowBits, int highBits, int qjl, bool residual, bool unbiased = false)
      : s(s), lowBits(lowBits), highBits(highBits), split(highBits == lowBits ? s.d : s.d / 2),
        qjl(qjl), residual(residual), unbiased(unbiased), qjlRot(VectorRotation::FHT_KAC, s.d, QJL_SEED) {
    name = std::move(label);
    int d = s.d;
    lowBytes = (size_t)split * lowBits / 8;
    highBytes = (size_t)(d - split) * highBits / 8;
    rowBytes = lowBytes + highBytes;
    qjlBytes = qjl ? d / 8 : 0;
    codeBytes = (double)(rowBytes + qjlBytes);
    metaBytes = (residual ? 1 : 0) + (qjl == 2 ? 1 : 0);
    lowLevels = lloydMax(lowBits);
    highLevels = lloydMax(highBits);
    codes.assign(s.n * rowBytes, 0);
    qjlCodes.assign(s.n * qjlBytes, 0);
    double t0 = now();
    std::vector<int32_t> listOf(s.n);
    for (int l = 0; l < s.nlist; l++)
      for (size_t i = s.begin[l]; i < s.begin[l + 1]; i++) listOf[i] = l;

    std::vector<float> rowScale(s.n, 1.0f / std::sqrt((float)d));
    if (residual) {
      parallel(THREADS, s.n, 4096, [&](int, size_t b, size_t e) {
        for (size_t i = b; i < e; i++) {
          const float* c = &s.centroids[(size_t)listOf[i] * d];
          float n2 = 0;
          for (int j = 0; j < d; j++) n2 += (s.x[i * d + j] - c[j]) * (s.x[i * d + j] - c[j]);
          rowScale[i] = std::sqrt(std::max(n2, 1e-12f) / d);
        }
      });
      quantizeLog(rowScale, scale, logMin, logStep);
    }
    std::vector<float> norms(qjl ? s.n : 0);
    // |r|^2 / <levels, r> per row: makes <q, levels> * alpha an unbiased estimate
    // of <q, r> (RaBitQ's correction), where the plain reconstruction shrinks it.
    std::vector<float> alpha(unbiased ? s.n : 0);
    parallel(THREADS, s.n, 1024, [&](int, size_t b, size_t e) {
      std::vector<float> v(d), rec(d), rr(d);
      for (size_t i = b; i < e; i++) {
        const float* x = &s.x[i * d];
        const float* c = residual ? &s.centroids[(size_t)listOf[i] * d] : nullptr;
        float sc = residual ? decodeLog(scale[i], logMin, logStep) : rowScale[i];
        for (int j = 0; j < d; j++) v[j] = c ? x[j] - c[j] : x[j];
        encodeRange(v.data(), 0, split, lowBits, lowLevels, sc, &codes[i * rowBytes], rec.data());
        encodeRange(v.data(), split, d, highBits, highLevels, sc, &codes[i * rowBytes + lowBytes], rec.data());
        if (unbiased) {
          float n2 = dotF(v.data(), v.data(), d), vr = dotF(v.data(), rec.data(), d);
          alpha[i] = vr > 0 ? n2 / vr * sc : sc;
        }
        if (!qjl) continue;
        for (int j = 0; j < d; j++) v[j] -= rec[j];
        norms[i] = std::sqrt(dotF(v.data(), v.data(), d));
        qjlRot.apply(v.data(), rr.data());
        uint8_t* out = &qjlCodes[i * qjlBytes];
        for (int j = 0; j < d; j++) if (rr[j] >= 0) out[j / 8] |= (uint8_t)(1 << (j % 8));
      }
    });
    if (qjl == 1) {
      double sum = 0;
      for (float n : norms) sum += n;
      sharedNorm = (float)(sum / s.n);
    } else if (qjl == 2) {
      quantizeLog(norms, qjlNorm, normMin, normStep);
    }
    if (unbiased) quantizeLog(alpha, scale, logMin, logStep);
    encodeSecs = now() - t0;
  }

  static void quantizeLog(const std::vector<float>& v, std::vector<uint8_t>& out, float& lo, float& step) {
    float mn = INFINITY, mx = -INFINITY;
    for (float f : v) {
      float l = std::log(std::max(f, 1e-9f));
      mn = std::min(mn, l);
      mx = std::max(mx, l);
    }
    lo = mn;
    step = std::max((mx - mn) / 255, 1e-9f);
    out.resize(v.size());
    for (size_t i = 0; i < v.size(); i++)
      out[i] = (uint8_t)std::clamp<long>(std::lround((std::log(std::max(v[i], 1e-9f)) - lo) / step), 0, 255);
  }
  static float decodeLog(uint8_t c, float lo, float step) { return std::exp(lo + step * c); }

  static void encodeRange(const float* v, int from, int to, int bits, const std::vector<float>& levels,
                          float scale, uint8_t* out, float* rec) {
    int k = (int)levels.size();
    for (int j = from; j < to; j++) {
      float u = v[j] / scale;
      int c = 0;
      while (c + 1 < k && u > (levels[c] + levels[c + 1]) / 2) c++;
      rec[j] = levels[c] * scale;
      size_t pos = (size_t)(j - from) * bits;
      unsigned w = (unsigned)c << (pos % 8);
      out[pos / 8] |= (uint8_t)w;
      if (w >> 8) out[pos / 8 + 1] |= (uint8_t)(w >> 8);
    }
  }

  struct Scan : Scanner {
    const TQMethod& m;
    Unpacker low, high, sign;
    const float* q = nullptr;
    std::vector<float> rq;
    float base = 0;
    int list = 0;
    explicit Scan(const TQMethod& m)
        : m(m), low(m.lowBits, m.lowLevels), high(m.highBits, m.highLevels), sign(1, {-1.0f, 1.0f}), rq(m.s.d) {}
    void setQuery(const float* v) override {
      q = v;
      if (m.qjl) m.qjlRot.apply(q, rq.data());
    }
    void setList(int l) override {
      base = m.residual ? dotF(q, &m.s.centroids[(size_t)l * m.s.d], m.s.d) : 0;
    }
    void score(size_t b, size_t e, float* out) override {
      int d = m.s.d;
      float unit = 1.0f / std::sqrt((float)d);
      // <q, r> ~= |r| * sqrt(pi / (2 d)) * <sign(R r), R q>
      float qjlK = std::sqrt((float)M_PI / (2 * d));
      for (size_t i = b; i < e; i++) {
        const uint8_t* code = &m.codes[i * m.rowBytes];
        float dot = low.dot(q, code, m.split);
        if (m.split < d) dot += high.dot(q + m.split, code + m.lowBytes, d - m.split);
        float s = base + dot * (m.residual ? decodeLog(m.scale[i], m.logMin, m.logStep) : unit);
        if (m.qjl) {
          float norm = m.qjl == 1 ? m.sharedNorm : decodeLog(m.qjlNorm[i], m.normMin, m.normStep);
          s += norm * qjlK * sign.dot(rq.data(), &m.qjlCodes[i * m.qjlBytes], d);
        }
        out[i - b] = s;
      }
    }
  };
  std::unique_ptr<Scanner> scanner() const override { return std::make_unique<Scan>(*this); }
};

// Plain 8-bit product quantization (FAISS), the reference for < 30 B at 768-d.
struct PQMethod : Method {
  const Space& s;
  faiss::ProductQuantizer pq;
  std::vector<uint8_t> codes;
  PQMethod(const Space& s, int m) : s(s), pq(s.d, m, 8) {
    name = "PQ" + std::to_string(m);
    codeBytes = m;
    double t0 = now();
    omp_set_num_threads(THREADS);
    size_t nt = std::min<size_t>(s.n, 25600), step = s.n / nt;
    std::vector<float> train(nt * s.d);
    for (size_t i = 0; i < nt; i++) std::copy_n(&s.x[i * step * s.d], s.d, &train[i * s.d]);
    pq.cp.niter = 10;
    pq.train(nt, train.data());
    codes.resize(s.n * m);
    pq.compute_codes(s.x.data(), codes.data(), s.n);
    encodeSecs = now() - t0;
    omp_set_num_threads(1);
  }
  struct Scan : Scanner {
    const PQMethod& p;
    std::vector<float> table;
    explicit Scan(const PQMethod& p) : p(p), table(p.pq.M * 256) {}
    void setQuery(const float* q) override { p.pq.compute_inner_prod_table(q, table.data()); }
    void setList(int) override {}
    void score(size_t b, size_t e, float* out) override {
      size_t m = p.pq.M;
      for (size_t i = b; i < e; i++) {
        const uint8_t* c = &p.codes[i * m];
        float a = 0, z = 0;
        size_t j = 0;
        for (; j + 2 <= m; j += 2) {
          a += table[j * 256 + c[j]];
          z += table[(j + 1) * 256 + c[j + 1]];
        }
        out[i - b] = a + z;
      }
    }
  };
  std::unique_ptr<Scanner> scanner() const override { return std::make_unique<Scan>(*this); }
};

// ---------------------------------------------------------------- evaluation

static void search(const Space& s, Scanner& sc, size_t qi, int nprobe, TopK& top, size_t& scanned) {
  alignas(64) float out[RaBitQScorer::BLOCK_ROWS];
  sc.setQuery(&s.q[qi * s.d]);
  for (int p = 0; p < nprobe; p++) {
    int l = s.probes[qi * s.nlist + p];
    size_t b = s.begin[l], e = s.begin[l + 1];
    if (b == e) continue;
    sc.setList(l);
    for (size_t at = b; at < e; at += RaBitQScorer::BLOCK_ROWS) {
      size_t stop = std::min(e, at + RaBitQScorer::BLOCK_ROWS);
      sc.score(at, stop, out);
      for (size_t i = at; i < stop; i++) top.offer(out[i - at], s.ids[i]);
    }
    scanned += e - b;
  }
}

static void evaluate(const Data& data, const Space& s, const Method& m, FILE* csv) {
  std::vector<int> probes;
  for (int p : {8, 16, 32, 64, 128})
    if (p < s.nlist) probes.push_back(p);
  probes.push_back(s.nlist);
  double ovh = ((double)s.nlist * s.d * 4 + (s.nlist + 1) * 8.0) / s.n;
  for (int nprobe : probes) {
    std::vector<double> r0(s.nq), r1(s.nq), scannedPer(s.nq), pages(s.nq);
    double t0 = now();
    parallel(THREADS, s.nq, 4, [&](int, size_t b, size_t e) {
      auto sc = m.scanner();
      for (size_t qi = b; qi < e; qi++) {
        TopK top;
        size_t scanned = 0;
        search(s, *sc, qi, nprobe, top, scanned);
        top.sortDesc();
        const int32_t* gt = &data.gt[qi * GT_K];
        r0[qi] = recall10(top.h, top.n, gt);
        Hit exact[RESCORE_K];
        for (int i = 0; i < top.n; i++)
          exact[i] = {dotF(&data.queries[qi * FULL], &data.corpus[(size_t)top.h[i].id * FULL], FULL), top.h[i].id};
        std::sort(exact, exact + top.n, TopK::cmp);
        r1[qi] = recall10(exact, top.n, gt);
        scannedPer[qi] = (double)scanned;
        // 4 KiB pages of the probed lists (codes, meta, packed ids, contiguous per list).
        double pg = 0;
        for (int p = 0; p < nprobe; p++) {
          int l = s.probes[qi * s.nlist + p];
          double bytes = (double)(s.begin[l + 1] - s.begin[l]) * (m.codeBytes + m.metaBytes + s.idBytes);
          if (bytes > 0) pg += std::ceil(bytes / 4096);
        }
        pages[qi] = pg;
      }
    });
    double batch = now() - t0;
    // Single-thread latency over a fixed prefix of the queries, no rescore.
    size_t nl = std::min<size_t>(nprobe == s.nlist && s.n >= 1000000 ? 20 : 100, s.nq);
    std::vector<double> lat(nl);
    auto sc = m.scanner();
    double total = 0;
    for (size_t qi = 0; qi < nl; qi++) {
      TopK top;
      size_t scanned = 0;
      double a = now();
      search(s, *sc, qi, nprobe, top, scanned);
      lat[qi] = (now() - a) * 1e6;
      total += lat[qi];
    }
    std::sort(lat.begin(), lat.end());
    auto mean = [](const std::vector<double>& v) {
      double t = 0;
      for (double x : v) t += x;
      return t / v.size();
    };
    rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double encodeRate = m.encodeSecs > 0 ? s.n / m.encodeSecs : 0;
    double buildRate = s.n / (s.rotateSecs + s.trainSecs + s.assignSecs + m.encodeSecs);
    double allIn = m.codeBytes + m.metaBytes + s.idBytes + ovh;
    std::fprintf(csv,
                 "%zu,%s,%d,%d,%d,%.2f,%.2f,8,%.3f,%.3f,%.3f,%.4f,%.4f,%.0f,%.0f,%.1f,%.1f,%.0f,%.1f,%.0f,%.0f,%.0f\n",
                 s.n, m.name.c_str(), s.d, s.nlist, nprobe, m.codeBytes, m.metaBytes, s.idBytes, ovh, allIn,
                 mean(r0), mean(r1), lat[nl / 2], lat[std::min(nl - 1, nl * 99 / 100)], nl / total * 1e6,
                 s.nq / batch, mean(scannedPer), mean(pages), encodeRate, buildRate, ru.ru_maxrss / 1024.0);
    std::fflush(csv);
  }
  std::fprintf(stderr, "[%zu] d=%d %s done\n", s.n, s.d, m.name.c_str());
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: spike DATA_DIR ROWS [THREADS [gate-only]]\n");
    return 1;
  }
  std::string dir = argv[1];
  Data data;
  data.n = std::stoul(argv[2]);
  if (argc > 3) THREADS = std::stoi(argv[3]);
  data.nq = 1000;
  data.corpus = readFile<float>(dir + "/corpus.f32", data.n * FULL);
  data.queries = readFile<float>(dir + "/queries.f32", data.nq * FULL);
  data.gt = readFile<int32_t>(dir + "/gt.i32", data.nq * GT_K);
  parallel(THREADS, data.n, 4096, [&](int, size_t b, size_t e) {
    for (size_t i = b; i < e; i++) normalize(&data.corpus[i * FULL], FULL);
  });
  for (size_t i = 0; i < data.nq; i++) normalize(&data.queries[i * FULL], FULL);

  // Doc-id alignment gate: exact FP32 brute force must reproduce the ground truth.
  // Strict: same ids as the ground truth. Tie-aware: an id outside its top 10
  // also counts when its score is within float32 rounding of the 10th score.
  std::vector<double> r(data.nq), tied(data.nq), gap(data.nq);
  parallel(THREADS, data.nq, 1, [&](int, size_t b, size_t e) {
    for (size_t qi = b; qi < e; qi++) {
      TopK top;
      for (size_t i = 0; i < data.n; i++) {
        float v = dotF(&data.queries[qi * FULL], &data.corpus[i * FULL], FULL);
        if (v > top.threshold()) top.offer(v, (uint32_t)i);
      }
      top.sortDesc();
      const int32_t* gt = &data.gt[qi * GT_K];
      r[qi] = recall10(top.h, top.n, gt);
      float tenth = dotF(&data.queries[qi * FULL], &data.corpus[(size_t)gt[9] * FULL], FULL);
      for (int i = 0; i < 10; i++) {
        bool member = std::find(gt, gt + 10, (int32_t)top.h[i].id) != gt + 10;
        if (member || top.h[i].score >= tenth - 1e-6f) tied[qi] += 0.1;
        if (!member) gap[qi] = std::max(gap[qi], (double)std::abs(top.h[i].score - tenth));
      }
    }
  });
  double sum = 0, sumTied = 0, maxGap = 0;
  for (size_t i = 0; i < data.nq; i++) {
    sum += r[i];
    sumTied += tied[i];
    maxGap = std::max(maxGap, gap[i]);
  }
  std::fprintf(stderr,
               "[%zu] brute-force FP32 recall@10: strict %.4f, tie-aware %.4f, max non-member score gap %.2g (%zu queries)\n",
               data.n, sum / data.nq, sumTied / data.nq, maxGap, data.nq);
  if (sumTied / data.nq < 0.99999) return 2;
  if (argc > 4) return 0;  // gate only

  FILE* csv = stdout;
  std::fprintf(csv, "rows,method,dims,nlist,nprobe,code_b,meta_b,id_raw_b,id_packed_b,ivf_b,all_in_b,"
                    "recall,recall_rescore,p50_us,p99_us,qps1,qps_mt,scanned,pages,encode_vps,build_vps,peak_rss_mb\n");

  for (int d : {768, 512, 384, 256, 192, 128}) {
    Space s = buildSpace(data, d);
    std::fprintf(stderr, "[%zu] d=%d rotate %.1fs train %.1fs assign %.1fs id %.2f B\n", data.n, d, s.rotateSecs,
                 s.trainSecs, s.assignSecs, s.idBytes);
    omp_set_num_threads(1);
    auto run = [&](const Method& m) { evaluate(data, s, m, csv); };
    run(FlatMethod(s));
    run(RaBitQMethod(s, 1));
    if (d == FULL) {
      run(RaBitQMethod(s, 2));
      run(RaBitQMethod(s, 3));
      run(RaBitQMethod(s, 4));
      run(TQMethod(s, "TQ4", 4, 4, 0, false));
      run(TQMethod(s, "TQ2.5", 2, 3, 0, false));
      run(PQMethod(s, 96));
      run(PQMethod(s, 24));
    }
    for (int bits : {2, 1}) {
      std::string b = std::to_string(bits);
      run(TQMethod(s, "TQ" + b, bits, bits, 0, false));
      run(TQMethod(s, "TQ" + b + "+QJL", bits, bits, 1, false));
      run(TQMethod(s, "TQ" + b + "+QJLn", bits, bits, 2, false));
      run(TQMethod(s, "TQr" + b, bits, bits, 0, true));
      run(TQMethod(s, "TQr" + b + "u", bits, bits, 0, true, true));
    }
  }
}
