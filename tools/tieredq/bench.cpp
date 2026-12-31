// SPDX-License-Identifier: Apache-2.0
#include "luxir/codec/TieredQ.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Contiguous little-endian arrays from the #613 prep.py script.
template <class T>
std::vector<T> load(std::string name, size_t count) {
  std::ifstream in(name + ".npy", std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  std::string header;
  std::getline(in, header);
  std::vector<T> v(count);
  in.read((char*)v.data(), count * sizeof(T));
  return v;
}

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) return 2;
  std::string path = argv[1], rung = argv[2];
  int n = rung == "10k" ? 10000 : rung == "100k" ? 100000 : 1000000;
  float rate = std::stof(argv[3]);
  int maxThreads = std::stoi(argv[4]);
  if (rung != "10k" && rung != "100k" && rung != "1m") return 2;
  if (maxThreads < 1 || maxThreads > 8) return 2;
  auto x = load<float>(path + "/corpus", n * 768);
  auto q = load<float>(path + "/queries", 1000 * 768);
  auto gt = load<int64_t>(path + "/gt-" + rung, 10000);
  auto start = Clock::now();
  auto index = luxir::TieredQ::build(x, 768, 1000, rate);
  auto bytes = index.write();
  auto unpadded = bytes.size();
  bytes.resize((unpadded + n - 1) / n * n);
  double seconds = elapsed(start);
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  std::cout << "build " << n << " " << rate << " " << unpadded << " " << n / seconds << " " << usage.ru_maxrss
            << std::endl;
  index = {};
  index = luxir::TieredQ::read(bytes);
  for (int np : {64, 128, 1000})
    for (bool gate : {false, true}) {
      if (argc == 6 && np != std::stoi(argv[5])) continue;
      for (int c = 1; c <= maxThreads; c *= 2) {
        int passes = np == 1000 ? 1 : 3;
        std::vector<int> hits(c);
        // A shared queue models independent callers submitting the next
        // request as soon as a worker completes, even on a busy core.
        bool queued = std::getenv("TIEREDQ_QUEUE") != nullptr;
        std::atomic<int> next{0};
        auto run = [&](int thread) {
          auto claim = [&] { return next.fetch_add(1, std::memory_order_relaxed); };
          for (int v = queued ? claim() : thread; v < passes*1000; v = queued ? claim() : v+c) {
            int i = v % 1000;
            auto result = index.search(q.data() + 768 * i, 10, np, gate);
            auto first = gt.data() + 10 * i;
            for (auto hit : result) hits[thread] += std::find(first, first + 10, hit.second) != first + 10;
          }
        };
        start = Clock::now();
        std::vector<std::thread> workers;
        for (int j = 1; j < c; ++j) workers.emplace_back(run, j);
        run(0);
        for (auto& worker : workers) worker.join();
        double qps = passes*1000 / elapsed(start);
        int total = 0;
        for (auto h : hits) total += h;
        std::cout << "scan " << n << " " << rate << " " << np << " " << gate << " " << c << " " << total / (passes*10000.)
                  << " " << qps << std::endl;
      }
    }
}
