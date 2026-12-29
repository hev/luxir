// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir_main.h"

#ifdef __SANITIZE_ADDRESS__
// Statically linked libgomp does not free a thread's OpenMP settings when the
// thread exits, so each TBB worker that ran arena work and exited before the
// leak check is reported (see LuxirNode::ArenaThreadNamer).
extern "C" const char* __lsan_default_suppressions() { return "leak:gomp_malloc\n"; }
#endif

int main(int argc, char** argv) {
  return luxir_main(argc, argv, luxir::addConfiguredPlugins);
}
