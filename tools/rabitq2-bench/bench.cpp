// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
//
// No-rescore 2-bit RaBitQ: FAISS against RaBitQ2Scorer, with Luxir's 1-bit
// scorer as the other baseline. Cosine (normalized inner product), one IVF
// shared by all methods, codes completed as VectorIndexBuilder completes them.
// See README.md.
//
// usage: bench DATA_DIR ROWS   (DATA_DIR as written by prep.py)

#include "luxir/query/RaBitQ2Scorer.h"
#include "luxir/query/RaBitQScorer.h"
#include "luxir/util/VectorRotation.h"

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/impl/RaBitQUtils.h>

#include <omp.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using luxir::RaBitQ2List;
using luxir::RaBitQ2Scorer;
using luxir::RaBitQ2TopK;
using luxir::RaBitQScorer;
using luxir::VectorRotation;

static constexpr size_t D = 768, K = 10, GT_K = 100, NQ = 1000, NLIST = 1000;
static constexpr uint64_t ROTATION_SEED = 0x5ab17;  // VectorIndexBuilder::RABITQ_ROTATION_SEED
static constexpr int QUERY_BITS = 4;                // VectorAnnConfig::DEFAULT_RABITQ_QUERY_BITS
static constexpr int THREADS = 8;
// Each method's pass over the queries, taken in turn with the other methods'.
static constexpr int PASSES = 3;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "failed: %s\n", what);
    std::exit(1);
  }
}

template <class T>
static std::vector<T> readFile(const std::string& path, size_t n) {
  std::vector<T> v(n);
  FILE* f = std::fopen(path.c_str(), "rb");
  require(f && std::fread(v.data(), sizeof(T), n, f) == n, path.c_str());
  std::fclose(f);
  return v;
}

// fn(thread, i) for i < n on THREADS threads, each with one OpenMP thread.
static void parallel(size_t n, size_t grain, const std::function<void(int, size_t)>& fn) {
  std::atomic<size_t> next{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < THREADS; t++) {
    threads.emplace_back([&, t] {
      omp_set_num_threads(1);
      for (size_t b; (b = next.fetch_add(grain)) < n;) {
        for (size_t i = b; i < std::min(n, b + grain); i++) fn(t, i);
      }
    });
  }
  for (auto& t : threads) t.join();
}

static void prepare(float* rows, size_t n, const VectorRotation& rotation) {
  std::vector<std::vector<float>> scratch(THREADS, std::vector<float>(D));
  parallel(n, 4096, [&](int t, size_t i) {
    float* x = rows + i * D;
    float norm = 0;
    for (size_t j = 0; j < D; j++) norm += x[j] * x[j];
    float inverse = 1 / std::sqrt(norm);
    for (size_t j = 0; j < D; j++) scratch[t][j] = x[j] * inverse;
    rotation.apply(scratch[t].data(), x);
  });
}

// FAISS codes of one list, completed as VectorIndexBuilder::finishRaBitQCode
// completes them.
static void encode(const faiss::IndexIVFRaBitQ& index, const float* x, size_t n, const float* centroid,
                   faiss::idx_t list, int bits, uint8_t* codes) {
  std::vector<faiss::idx_t> listNos(n, list);
  index.encode_vectors((faiss::idx_t)n, x, listNos.data(), codes, false);
  for (size_t r = 0; r < n; r++) {
    double norm2 = 0, absSum = 0;
    for (size_t i = 0; i < D; i++) {
      double d = (double)x[r * D + i] - centroid[i];
      norm2 += d * d;
      absSum += std::abs(d);
    }
    uint8_t* factors = codes + r * index.code_size + D / 8;
    float multiplier = absSum > 0 ? (float)(norm2 * std::sqrt((double)D) / absSum) : 0;
    std::memcpy(factors + offsetof(faiss::rabitq_utils::SignBitFactors, dp_multiplier), &multiplier, 4);
    if (bits > 1) {
      double tan2 = absSum > 0 ? std::max(0.0, norm2 * D / (absSum * absSum) - 1) : 0;
      float error = (float)(1.9 * std::sqrt(norm2 * tan2 / (D - 1)));
      std::memcpy(factors + 8, &error, 4);
    }
  }
}

struct Result {
  std::vector<uint32_t> ids;  // NQ x K
  std::vector<double> micros;
  double qps1 = 0, qps8 = 0;
};

// One query's top K ids into `out` (K entries).
using Query = std::function<void(const float* q, uint32_t* out)>;

// `make` builds one thread's searcher.
// With `repeats` above 1, each query runs that many times before it is timed
// again, so its lists are in cache (the "hot" rows: kernel cost, not memory).
static Result run(const float* queries, const std::function<Query()>& make, int repeats = 1) {
  Result r;
  r.ids.assign(NQ * K, UINT32_MAX);
  r.micros.resize(NQ);
  omp_set_num_threads(1);
  Query one = make();
  for (size_t i = 0; i < 100; i++) one(queries + i * D, &r.ids[i * K]);  // warm up
  double start = now();
  for (size_t i = 0; i < NQ; i++) {
    for (int k = 1; k < repeats; k++) one(queries + i * D, &r.ids[i * K]);
    double t0 = now();
    one(queries + i * D, &r.ids[i * K]);
    r.micros[i] = (now() - t0) * 1e6;
  }
  r.qps1 = NQ / (now() - start);
  std::vector<Query> each;
  for (int t = 0; t < THREADS; t++) each.push_back(make());
  std::vector<uint32_t> sink(NQ * K);
  start = now();
  parallel(NQ * 4, 1, [&](int t, size_t i) { each[t](queries + (i % NQ) * D, &sink[(i % NQ) * K]); });
  r.qps8 = 4 * NQ / (now() - start);
  return r;
}

static double recall(const std::vector<uint32_t>& ids, const std::vector<int32_t>& gt) {
  size_t found = 0;
  for (size_t q = 0; q < NQ; q++) {
    for (size_t i = 0; i < K; i++) {
      for (size_t j = 0; j < K; j++) found += ids[q * K + i] == (uint32_t)gt[q * GT_K + j];
    }
  }
  return (double)found / (NQ * K);
}

int main(int argc, char** argv) {
  require(argc == 3, "usage: bench DATA_DIR ROWS");
  std::string dir = argv[1];
  size_t n = std::stoull(argv[2]);
  omp_set_num_threads(THREADS);

  auto x = readFile<float>(dir + "/corpus.f32", n * D);
  auto q = readFile<float>(dir + "/queries.f32", NQ * D);
  auto gt = readFile<int32_t>(dir + "/gt.i32", NQ * GT_K);
  VectorRotation rotation(VectorRotation::FHT_KAC, D, ROTATION_SEED);
  double t0 = now();
  prepare(x.data(), n, rotation);
  double rotateSecs = now() - t0;
  prepare(q.data(), NQ, rotation);

  t0 = now();
  omp_set_num_threads(THREADS);
  faiss::ClusteringParameters cp;
  cp.niter = 10;
  cp.spherical = true;
  cp.max_points_per_centroid = 100;
  cp.min_points_per_centroid = 1;
  cp.seed = 1234;
  faiss::Clustering clustering(D, NLIST, cp);
  faiss::IndexFlatIP quantizer(D);
  clustering.train(n, x.data(), quantizer);
  double trainSecs = now() - t0;
  const float* centroids = quantizer.get_xb();

  t0 = now();
  std::vector<float> dist(n);
  std::vector<faiss::idx_t> assign(n);
  quantizer.search(n, x.data(), 1, dist.data(), assign.data());
  std::vector<size_t> begin(NLIST + 1, 0);
  for (auto a : assign) begin[a + 1]++;
  for (size_t l = 0; l < NLIST; l++) begin[l + 1] += begin[l];
  std::vector<uint32_t> ids(n);
  {
    std::vector<size_t> at(begin.begin(), begin.end() - 1);
    for (size_t i = 0; i < n; i++) ids[at[assign[i]]++] = (uint32_t)i;
  }
  std::vector<float> ordered(n * D);
  parallel(n, 4096, [&](int, size_t i) { std::copy_n(&x[(size_t)ids[i] * D], D, &ordered[i * D]); });
  double assignSecs = now() - t0;
  x = {};

  faiss::IndexIVFRaBitQ two(&quantizer, D, NLIST, faiss::METRIC_INNER_PRODUCT, true, (uint8_t)2);
  faiss::IndexIVFRaBitQ one(&quantizer, D, NLIST, faiss::METRIC_INNER_PRODUCT, true, (uint8_t)1);
  two.is_trained = one.is_trained = true;
  two.qb = one.qb = QUERY_BITS;
  require(two.code_size == RaBitQ2List::faissCodeSize(D), "2-bit code layout");
  std::vector<uint8_t> codes2(n * two.code_size), codes1(n * one.code_size);
  t0 = now();
  parallel(NLIST, 1, [&](int, size_t l) {
    size_t b = begin[l], count = begin[l + 1] - b;
    if (count == 0) return;
    encode(two, &ordered[b * D], count, centroids + l * D, (faiss::idx_t)l, 2, &codes2[b * two.code_size]);
  });
  double encodeSecs = now() - t0;
  // The compact lists, gated and not.
  std::vector<std::vector<uint8_t>> packed[2];
  double packSecs[2];
  for (int gated = 0; gated < 2; gated++) {
    packed[gated].resize(NLIST);
    t0 = now();
    parallel(NLIST, 1, [&](int, size_t l) {
      size_t b = begin[l], count = begin[l + 1] - b;
      RaBitQ2List::pack(&codes2[b * two.code_size], two.code_size, &ids[b], count, D, gated, packed[gated][l]);
    });
    packSecs[gated] = now() - t0;
  }
  std::vector<RaBitQ2List> views[2];
  size_t listBytes[2] = {0, 0};
  for (int gated = 0; gated < 2; gated++) {
    for (size_t l = 0; l < NLIST; l++) {
      views[gated].push_back(RaBitQ2List::view(packed[gated][l].data(), begin[l + 1] - begin[l], D, gated));
      listBytes[gated] += packed[gated][l].size();
    }
  }
  parallel(NLIST, 1, [&](int, size_t l) {
    size_t b = begin[l], count = begin[l + 1] - b;
    if (count == 0) return;
    encode(one, &ordered[b * D], count, centroids + l * D, (faiss::idx_t)l, 1, &codes1[b * one.code_size]);
  });
  ordered = {};
  omp_set_num_threads(THREADS);
  {
    // FAISS adds by list number prefix, in row order.
    size_t prefix = two.coarse_code_size();
    std::vector<uint8_t> sa(two.code_size + prefix);
    for (size_t l = 0; l < NLIST; l++) {
      for (size_t r = begin[l]; r < begin[l + 1]; r++) {
        faiss::idx_t id = ids[r];
        two.invlists->add_entry(l, id, &codes2[r * two.code_size]);
      }
    }
    two.ntotal = (faiss::idx_t)n;
  }

  // Sizes. The IVF overhead is the FP32 centroids plus a 16-byte list entry.
  size_t idBytes = listBytes[0] - n * (two.code_size - RaBitQ2List::GATE_BYTES);
  double ivf = (double)NLIST * (D * 4 + 16) / n;
  double perId = (double)idBytes / n;
  std::printf("# bytes: rows=%zu layout,code,factors,ids,ivf,all_in\n", n);
  std::printf("B,compact-full,192,8,%.3f,%.2f,%.2f\n", perId, ivf, (double)listBytes[0] / n + ivf);
  std::printf("B,compact-gated,192,20,%.3f,%.2f,%.2f\n", perId, ivf, (double)listBytes[1] / n + ivf);
  std::printf("B,luxir-2bit-today-no-fp32,192,24,4,%.2f,%.2f\n", ivf, 220 + ivf);
  std::printf("B,luxir-1bit-today-no-fp32,96,12,4,%.2f,%.2f\n", ivf, 112 + ivf);
  std::printf("# build: rotate_s=%.2f train_s=%.2f assign_s=%.2f encode_s=%.2f pack_full_s=%.3f pack_gated_s=%.3f"
              " index_kvec_s=%.1f index_with_train_kvec_s=%.1f\n",
              rotateSecs, trainSecs, assignSecs, encodeSecs, packSecs[0], packSecs[1],
              n / (rotateSecs + assignSecs + encodeSecs + packSecs[1]) / 1e3,
              n / (rotateSecs + trainSecs + assignSecs + encodeSecs + packSecs[1]) / 1e3);
  std::printf("method,nprobe,r10,p50_us,p99_us,qps_1t,qps_8t,speedup_p50_vs_faiss,refined_frac\n");

  std::atomic<size_t> scanned{0}, refined{0};
  auto ours = [&](size_t nprobe, int gated, RaBitQ2Scorer::Level level) {
    return std::function<Query()>([&, nprobe, gated, level]() -> Query {
      auto probes = std::make_shared<std::vector<faiss::idx_t>>(nprobe);
      auto distances = std::make_shared<std::vector<float>>(nprobe);
      return [&, nprobe, gated, level, probes, distances](const float* query, uint32_t* out) {
        quantizer.search(1, query, (faiss::idx_t)nprobe, distances->data(), probes->data());
        RaBitQ2Scorer scorer(D, true, query, level);
        RaBitQ2TopK top(K);
        size_t rows = 0, full = 0;
        for (faiss::idx_t l : *probes) {
          if (l < 0 || views[gated][l].rows == 0) continue;
          scorer.setList(centroids + (size_t)l * D);
          full += scorer.search(views[gated][l], (uint32_t)l, gated, top);
          rows += views[gated][l].rows;
        }
        size_t i = 0;
        for (const auto& hit : top.sorted()) out[i++] = views[gated][hit.list].id(hit.row);
        scanned.fetch_add(rows, std::memory_order_relaxed);
        refined.fetch_add(full, std::memory_order_relaxed);
      };
    });
  };
  auto faissSearch = [&](size_t nprobe) {
    return std::function<Query()>([&, nprobe]() -> Query {
      return [&, nprobe](const float* query, uint32_t* out) {
        faiss::IVFRaBitQSearchParameters params;
        params.nprobe = nprobe;
        params.qb = QUERY_BITS;
        float scores[K];
        faiss::idx_t labels[K];
        two.search(1, query, K, scores, labels, &params);
        for (size_t i = 0; i < K; i++) out[i] = (uint32_t)labels[i];
      };
    });
  };
  // FAISS's full multi-bit distance on every probed row, without its 1-bit
  // stage: the float reference for the ungated kernel.
  auto faissAll = [&](size_t nprobe) {
    return std::function<Query()>([&, nprobe]() -> Query {
      auto probes = std::make_shared<std::vector<faiss::idx_t>>(nprobe);
      auto distances = std::make_shared<std::vector<float>>(nprobe);
      return [&, nprobe, probes, distances](const float* query, uint32_t* out) {
        quantizer.search(1, query, (faiss::idx_t)nprobe, distances->data(), probes->data());
        RaBitQ2TopK top(K);
        for (faiss::idx_t l : *probes) {
          if (l < 0 || begin[l + 1] == begin[l]) continue;
          std::unique_ptr<faiss::FlatCodesDistanceComputer> dc(
              two.rabitq.get_distance_computer(QUERY_BITS, centroids + (size_t)l * D));
          dc->set_query(query);
          for (size_t r = begin[l]; r < begin[l + 1]; r++) {
            top.offer(dc->distance_to_code(&codes2[r * two.code_size]), (uint32_t)l, (uint32_t)r);
          }
        }
        size_t i = 0;
        for (const auto& hit : top.sorted()) out[i++] = ids[hit.row];
      };
    });
  };
  auto luxirOne = [&](size_t nprobe) {
    return std::function<Query()>([&, nprobe]() -> Query {
      auto probes = std::make_shared<std::vector<faiss::idx_t>>(nprobe);
      auto distances = std::make_shared<std::vector<float>>(nprobe);
      return [&, nprobe, probes, distances](const float* query, uint32_t* out) {
        quantizer.search(1, query, (faiss::idx_t)nprobe, distances->data(), probes->data());
        RaBitQScorer scorer(D, QUERY_BITS, true, query);
        RaBitQ2TopK top(K);
        float scores[RaBitQScorer::BLOCK_ROWS];
        for (faiss::idx_t l : *probes) {
          if (l < 0 || begin[l + 1] == begin[l]) continue;
          scorer.setList(centroids + (size_t)l * D, RaBitQScorer::ROW_KERNEL);
          for (size_t b = begin[l]; b < begin[l + 1]; b += RaBitQScorer::BLOCK_ROWS) {
            size_t count = std::min(RaBitQScorer::BLOCK_ROWS, begin[l + 1] - b);
            scorer.score(&codes1[b * one.code_size], one.code_size, count, scores);
            for (size_t i = 0; i < count; i++) top.offer(scores[i], (uint32_t)l, (uint32_t)(b + i));
          }
        }
        size_t i = 0;
        for (const auto& hit : top.sorted()) out[i++] = ids[hit.row];
      };
    });
  };

  struct Method {
    std::string name;
    std::function<Query()> make;
    Result result;
    size_t scanned = 0, refined = 0;
  };
  for (size_t nprobe : {16, 32, 64, 128, 1000}) {
    // 16 lists fit in cache once a query has read them.
    bool hot = nprobe == 16, sweep = nprobe < NLIST;
    std::vector<Method> methods;
    auto add = [&](const std::string& name, std::function<Query()> make) {
      methods.push_back({hot ? name + "-hot" : name, std::move(make), {}, 0, 0});
    };
    add("faiss-2bit", faissSearch(nprobe));
    if (sweep) {
      add("faiss-2bit-all-rows", faissAll(nprobe));
      add("luxir-1bit", luxirOne(nprobe));
    }
    add("simd-2bit-full", ours(nprobe, 0, RaBitQ2Scorer::Level::BEST));
    add("simd-2bit-gated", ours(nprobe, 1, RaBitQ2Scorer::Level::BEST));
    if (nprobe == 128) {
      add("avx2-2bit-full", ours(nprobe, 0, RaBitQ2Scorer::Level::AVX2));
      add("avx2-2bit-gated", ours(nprobe, 1, RaBitQ2Scorer::Level::AVX2));
    }
    for (int pass = 0; pass < PASSES; pass++) {
      for (auto& m : methods) {
        scanned = 0;
        refined = 0;
        Result r = run(q.data(), m.make, hot ? 4 : 1);
        m.scanned = scanned;
        m.refined = refined;
        if (pass == 0) {
          m.result = std::move(r);
          continue;
        }
        require(r.ids == m.result.ids, "results differ between passes");
        // The best of the passes: what other load on the host took is left out.
        for (size_t i = 0; i < NQ; i++) m.result.micros[i] = std::min(m.result.micros[i], r.micros[i]);
        m.result.qps1 = std::max(m.result.qps1, r.qps1);
        m.result.qps8 = std::max(m.result.qps8, r.qps8);
      }
    }
    double faissP50 = 0;
    for (auto& m : methods) {
      Result& r = m.result;
      std::sort(r.micros.begin(), r.micros.end());
      if (faissP50 == 0) faissP50 = r.micros[NQ / 2];
      std::printf("%s,%zu,%.4f,%.0f,%.0f,%.0f,%.0f,%.2f,", m.name.c_str(), nprobe, recall(r.ids, gt),
                  r.micros[NQ / 2], r.micros[NQ * 99 / 100], r.qps1, r.qps8, faissP50 / r.micros[NQ / 2]);
      if (m.scanned > 0) std::printf("%.4f", (double)m.refined / m.scanned);
      std::printf("\n");
    }
    std::fflush(stdout);
  }
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  std::printf("# peak_rss_mb=%.0f\n", usage.ru_maxrss / 1024.0);
}
