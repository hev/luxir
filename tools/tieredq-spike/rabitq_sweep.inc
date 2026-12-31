  // Inserted into tools/rabitq2-bench/bench.cpp by rabitq_sweep.sh: sustained
  // throughput at nprobe 128 with 1, 2, 4 and 8 callers, then exit.
  for (int pass = 0; pass < 3; pass++) {
    for (int callers : {1, 2, 4, 8}) {
      std::pair<const char*, std::function<Query()>> methods[] = {
          {"rabitq2-gated", ours(128, 1, RaBitQ2Scorer::Level::BEST)}, {"rabitq1", luxirOne(128)}};
      for (auto& [name, make] : methods) {
        std::vector<Query> each;
        for (int t = 0; t < callers; t++) each.push_back(make());
        std::atomic<size_t> done{0};
        double start = now(), end = start + 4;
        std::vector<std::thread> workers;
        for (int t = 0; t < callers; t++) {
          workers.emplace_back([&, t] {
            omp_set_num_threads(1);
            uint32_t out[K];
            for (size_t i = t * NQ / callers; now() < end; i++, done++) each[t](q.data() + (i % NQ) * D, out);
          });
        }
        for (auto& w : workers) w.join();
        std::printf("S,%s,%d,%.1f\n", name, callers, done / (now() - start));
        std::fflush(stdout);
      }
    }
  }
  return 0;
