// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/IndexIVFRaBitQFastScan.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/VectorTransform.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "AuxReader.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/api/luxir_types.hpp"
#include "luxir/store/Directory.h"
#include "luxir/store/InputStream.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"
#include "luxir/util/Once.h"

namespace luxir {

/// Fixed-width metadata for one vector aux index entry.  VectorIndexBuilder
/// packs this struct verbatim into AuxIndexInfo.opaque_meta; the reader copies
/// it back out.  Packed so the byte layout is the struct declaration, with no
/// implicit padding.  Native endianness: aux entries are rebuilt from the
/// segments they describe, never shipped between hosts.
LUXIR_UNALIGNED_START
struct VectorAuxMeta {
  int32_t dims = 0;
  int32_t metric = 0;       // raw luxir::api::VectorMetric value
  int32_t cosineNormalizeColumnOnRescore = 0;  // bool: raw cosine column, renorm at rescore
  int32_t engine = 0;       // ENGINE_IVF*: the overlay's codec
  int32_t nlist = 0;
  int32_t pqM = 0;          // ENGINE_IVFPQ only
  int32_t pqBits = 0;       // ENGINE_IVFPQ only
  int32_t rabitqBits = 0;   // RaBitQ engines only: bits per dimension

  // IVF + product quantization; the FAISS header is a bare IndexIVFPQ.
  static constexpr int32_t ENGINE_IVFPQ = 1;
  // IVF + RaBitQ; the FAISS header is IndexPreTransform(RandomRotationMatrix,
  // IndexIVFRaBitQ).  The IVF index lives in the rotated space, so queries
  // are rotated before coarse assignment and list scans.
  static constexpr int32_t ENGINE_IVFRABITQ = 2;
  // IVF + RaBitQ with FastScan lists: the FAISS header is
  // IndexPreTransform(RandomRotationMatrix, IndexIVFRaBitQFastScan).  Same
  // rotated space as ENGINE_IVFRABITQ, but the list payloads are padded
  // 32-vector blocks (see VectorAuxBlockListsFooter) scanned with SIMD lookups.
  static constexpr int32_t ENGINE_IVFRABITQ_FASTSCAN = 3;

  std::string toBytes() const {
    return std::string((const char*)this, sizeof(VectorAuxMeta));
  }

  /// Decode + validate.  Throws on size mismatch or unknown engine.
  static VectorAuxMeta fromBytes(std::string_view bytes, std::string_view auxName) {
    if (bytes.size() != sizeof(VectorAuxMeta)) {
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has invalid opaque_meta size {} (expected {})",
        auxName, bytes.size(), sizeof(VectorAuxMeta)));
    }
    VectorAuxMeta meta;
    std::memcpy(&meta, bytes.data(), sizeof(VectorAuxMeta));
    if (meta.engine != ENGINE_IVFPQ && meta.engine != ENGINE_IVFRABITQ
        && meta.engine != ENGINE_IVFRABITQ_FASTSCAN) {
      // (int32_t) copies: can't bind a reference to a packed field.
      throw std::runtime_error(std::format(
        "VectorAuxMeta: aux '{}' has unsupported vector engine {}",
        auxName, (int32_t)meta.engine));
    }
    return meta;
  }
} LUXIR_UNALIGNED_END;

/// Default IVF coarse-list count for n vectors: the sqrt(n) rule clamped to
/// [1, 4096].  Single source of truth for both the builder's per-segment
/// build-time nlist default (VectorIndexBuilder::chooseIvfNList) and the query
/// side's merge-stable REFERENCE list count, which defines the nprobe scan
/// fraction "as if one IVF index of nlist=sqrt(N)".  Keeping them on one rule
/// (and one 4096 cap) means the search-side reference cannot silently drift
/// from how segments are actually partitioned.
inline int32_t defaultIvfNList(int64_t n) {
  if (n <= 0) return 1;
  int64_t derived = (int64_t)std::sqrt((double)n);
  derived = std::clamp<int64_t>(derived, 1, 4096);
  return (int32_t)std::min<int64_t>(derived, n);
}

static_assert(sizeof(VectorAuxMeta) == 8 * sizeof(int32_t),
              "VectorAuxMeta layout is an on-disk contract");

/// y = rotation(x) for one vector.  FAISS's LinearTransform::apply_noalloc
/// is an SGEMM with one column.  On x86 OpenBLAS that takes the packed GEMM
/// path wherever no small-matrix kernel applies: about a matvec's cost at
/// d=768 on AVX-512 kernels, several times it at d=1536 or on AVX2 kernels.
/// Same layout as apply_noalloc: output i is the dot of row i of A (d_in
/// floats) with x, plus the bias.
inline void rotateVector(const faiss::LinearTransform& rotation, const float* x, float* y) {
  const float* A = rotation.A.data();
  for (int i = 0; i < rotation.d_out; i++) {
    y[i] = faiss::fvec_inner_product(A + (size_t)i * rotation.d_in, x, (size_t)rotation.d_in)
         + (rotation.have_bias ? rotation.b[i] : 0.0f);
  }
}

/// Process-wide dedup of RaBitQ rotation matrices.  Every RaBitQ overlay of
/// a given dims is built with the same fixed seed, so their d x d matrices
/// are identical; sharing one copy keeps the per-segment RAM cost at the
/// centroids instead of d^2 floats per overlay, and lets a query rotate once
/// per distinct matrix rather than once per segment.  Matches by content, so
/// a matrix from a different seed (or FAISS RNG) simply gets its own entry.
inline std::shared_ptr<const faiss::LinearTransform>
internVectorRotation(std::unique_ptr<faiss::LinearTransform> rotation) {
  static std::mutex mutex;
  static std::vector<std::weak_ptr<const faiss::LinearTransform>> entries;
  std::lock_guard<std::mutex> lock(mutex);
  std::erase_if(entries, [](const auto& w) { return w.expired(); });
  for (const auto& w : entries) {
    auto existing = w.lock();
    if (existing && existing->d_in == rotation->d_in && existing->d_out == rotation->d_out
        && existing->have_bias == rotation->have_bias
        && existing->A == rotation->A && existing->b == rotation->b) {
      return existing;
    }
  }
  std::shared_ptr<const faiss::LinearTransform> shared(std::move(rotation));
  entries.push_back(shared);
  return shared;
}

/// Trailing footer of a vector aux file.  The file layout (written by
/// VectorIndexBuilder, served by VectorAuxReader) keeps the FAISS blob down to
/// the index "header" (params + coarse quantizer + PQ codebooks or rotation + an empty
/// set of inverted lists) and stores the list payloads in Luxir's own layout
/// so they are served zero-copy from the file's memory view instead of being
/// deserialized into FAISS-owned RAM:
///
///   [0, H)    FAISS index blob (faiss::write_index with lists swapped empty)
///   [H8, S)   per-list sizes, int64[nlist]           (H8 = H padded to 8)
///   [S, I)    ids, int64[ntotal], concatenated in list order (8-aligned)
///   [I, C)    codes, uint8[ntotal * codeSize], same order
///   [.., end) this footer (8-aligned)
///
/// Native endianness, same contract as VectorAuxMeta: aux files are rebuilt
/// from the segments they describe, never shipped between hosts.
LUXIR_UNALIGNED_START
struct VectorAuxListsFooter {
  int64_t faissHeaderBytes = 0;
  int64_t nlist = 0;
  int64_t codeSize = 0;
  int64_t ntotal = 0;
  int32_t version = 0;
  int32_t magic = 0;

  static constexpr int32_t MAGIC = 0x4C495853;  // "SXIL"
  static constexpr int32_t VERSION = 1;

  static constexpr size_t align8(size_t n) noexcept { return (n + 7) & ~(size_t)7; }

  /// Section offsets within the file, derived from the footer fields.
  size_t sizesOffset() const noexcept { return align8((size_t)faissHeaderBytes); }
  size_t idsOffset() const noexcept { return sizesOffset() + (size_t)nlist * 8; }
  size_t codesOffset() const noexcept { return idsOffset() + (size_t)ntotal * 8; }
  size_t expectedFileBytes() const noexcept {
    // Unsigned multiply: ntotal/codeSize are file-controlled (read from the
    // footer before validation), so a corrupt footer could overflow a signed
    // int64 product (UB) inside the very check meant to reject it.
    return align8(codesOffset() + (uint64_t)ntotal * (uint64_t)codeSize) + sizeof(VectorAuxListsFooter);
  }

  /// Decode + validate the footer at the tail of a fileBytes-long file.
  static VectorAuxListsFooter fromFileTail(const char* base, size_t fileBytes,
                                           std::string_view auxName) {
    if (fileBytes < sizeof(VectorAuxListsFooter)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' file is {} bytes, smaller than the lists footer",
        auxName, fileBytes));
    }
    VectorAuxListsFooter f;
    std::memcpy(&f, base + fileBytes - sizeof(VectorAuxListsFooter), sizeof(f));
    if (f.magic != MAGIC) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' is not in the header+lists layout (bad magic)", auxName));
    }
    if (f.version != VERSION) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' has unsupported lists layout version {}",
        auxName, (int32_t)f.version));
    }
    // Bound each section against the actual file size *before* the offset math
    // so a crafted footer cannot wrap the unsigned sums in expectedFileBytes()
    // to coincidentally equal fileBytes.  Every section must fit within the
    // file; the ntotal*codeSize bound is phrased as a division to avoid
    // overflowing the product itself.  codeSize > 0 is checked first so the
    // division is safe via short-circuit.
    if (f.faissHeaderBytes <= 0 || f.nlist <= 0 || f.codeSize <= 0 || f.ntotal < 0
        || (uint64_t)f.faissHeaderBytes > fileBytes
        || (uint64_t)f.nlist > fileBytes / 8
        || (uint64_t)f.ntotal > fileBytes / 8
        || (uint64_t)f.ntotal > fileBytes / (uint64_t)f.codeSize
        || f.expectedFileBytes() != fileBytes) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' lists footer does not match file size {}",
        auxName, fileBytes));
    }
    return f;
  }
} LUXIR_UNALIGNED_END;

static_assert(sizeof(VectorAuxListsFooter) == 4 * sizeof(int64_t) + 2 * sizeof(int32_t),
              "VectorAuxListsFooter layout is an on-disk contract");

/// Trailing footer of a FastScan vector aux file (ENGINE_IVFRABITQ_FASTSCAN).
/// Same header-then-payload shape as VectorAuxListsFooter, but the code
/// payload is FAISS's BlockInvertedLists layout: every list is padded to whole
/// blocks of `bbs` vectors, each block `blockBytes` long (packed codes plus the
/// per-vector factor region), exactly what the SIMD scanner reads.
///
///   [0, H)    FAISS index blob (faiss::write_index with lists swapped empty)
///   [H8, S)   per-list vector counts, int64[nlist]          (H8 = H padded to 8)
///   [S, I)    ids, int64[ntotal], concatenated in list order (8-aligned)
///   [I64, C)  blocks, uint8[numBlocks * blockBytes]: list 0's
///             ceil(size/bbs) blocks, then list 1's, ... (I64 = I padded to 64)
///   [.., end) this footer (8-aligned)
///
/// The two footers end in the same (version, magic) pair, so the tail tells
/// which layout a file uses.  Native endianness, like VectorAuxMeta.
LUXIR_UNALIGNED_START
struct VectorAuxBlockListsFooter {
  int64_t faissHeaderBytes = 0;
  int64_t nlist = 0;
  int64_t blockBytes = 0;   // bytes per block of `bbs` vectors
  int64_t ntotal = 0;
  int64_t numBlocks = 0;    // sum over lists of ceil(size / bbs)
  int32_t bbs = 0;
  int32_t version = 0;
  int32_t magic = 0;

  static constexpr int32_t MAGIC = 0x4C425853;  // "SXBL"
  static constexpr int32_t VERSION = 1;

  static constexpr size_t align8(size_t n) noexcept { return (n + 7) & ~(size_t)7; }
  static constexpr size_t align64(size_t n) noexcept { return (n + 63) & ~(size_t)63; }

  size_t sizesOffset() const noexcept { return align8((size_t)faissHeaderBytes); }
  size_t idsOffset() const noexcept { return sizesOffset() + (size_t)nlist * 8; }
  size_t blocksOffset() const noexcept { return align64(idsOffset() + (size_t)ntotal * 8); }
  size_t expectedFileBytes() const noexcept {
    return align8(blocksOffset() + (uint64_t)numBlocks * (uint64_t)blockBytes)
         + sizeof(VectorAuxBlockListsFooter);
  }

  /// True iff the file tail carries this footer's magic.
  static bool matches(const char* base, size_t fileBytes) noexcept {
    if (fileBytes < sizeof(int32_t)) return false;
    int32_t m;
    std::memcpy(&m, base + fileBytes - sizeof(m), sizeof(m));
    return m == MAGIC;
  }

  /// Decode + validate the footer at the tail of a fileBytes-long file.  Every
  /// section is bounded against the file size before any offset arithmetic, so
  /// a corrupt footer cannot wrap the unsigned sums.
  static VectorAuxBlockListsFooter fromFileTail(const char* base, size_t fileBytes,
                                                std::string_view auxName) {
    if (fileBytes < sizeof(VectorAuxBlockListsFooter)) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' file is {} bytes, smaller than the block lists footer",
        auxName, fileBytes));
    }
    VectorAuxBlockListsFooter f;
    std::memcpy(&f, base + fileBytes - sizeof(VectorAuxBlockListsFooter), sizeof(f));
    if (f.magic != MAGIC || f.version != VERSION) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' has an unsupported block lists layout (magic {:#x}, version {})",
        auxName, (uint32_t)f.magic, (int32_t)f.version));
    }
    if (f.faissHeaderBytes <= 0 || f.nlist <= 0 || f.blockBytes <= 0 || f.ntotal < 0
        || f.numBlocks < 0 || f.bbs <= 0
        || (uint64_t)f.faissHeaderBytes > fileBytes
        || (uint64_t)f.nlist > fileBytes / 8
        || (uint64_t)f.ntotal > fileBytes / 8
        || (uint64_t)f.blockBytes > fileBytes
        || (uint64_t)f.numBlocks > fileBytes / (uint64_t)f.blockBytes
        // Every vector sits in some block, and each list adds at most one
        // partial block.
        || (uint64_t)f.ntotal > (uint64_t)f.numBlocks * (uint64_t)f.bbs
        || f.expectedFileBytes() != fileBytes) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: aux '{}' block lists footer does not match file size {}",
        auxName, fileBytes));
    }
    return f;
  }
} LUXIR_UNALIGNED_END;

static_assert(sizeof(VectorAuxBlockListsFooter) == 5 * sizeof(int64_t) + 3 * sizeof(int32_t),
              "VectorAuxBlockListsFooter layout is an on-disk contract");

/// Read-only faiss::InvertedLists serving codes + ids directly out of the aux
/// file's memory view (mmap for FSDirectory, owned buffer for RAMDir): FAISS
/// list scans read zero-copy through Directory instead of from a deserialized
/// RAM copy.  The owning VectorAuxReader keeps the backing InputFile alive
/// for the lifetime of the index.  ReadOnlyInvertedLists supplies throwing
/// add/update/resize.
class MmapInvertedLists final : public faiss::ReadOnlyInvertedLists {
  const faiss::idx_t* ids;      // all lists' ids, concatenated in list order
  const uint8_t* codes;         // all lists' codes, same order
  std::vector<size_t> offsets;  // prefix sums of list sizes, nlist+1 entries

public:
  MmapInvertedLists(size_t nlist, size_t codeSize, const int64_t* listSizes,
                    const faiss::idx_t* ids, const uint8_t* codes)
    : faiss::ReadOnlyInvertedLists(nlist, codeSize), ids(ids), codes(codes) {
    offsets.resize(nlist + 1);
    offsets[0] = 0;
    for (size_t i = 0; i < nlist; i++) {
      offsets[i + 1] = offsets[i] + (size_t)listSizes[i];
    }
  }

  size_t totalSize() const noexcept { return offsets.back(); }

  size_t list_size(size_t listNo) const override {
    return offsets[listNo + 1] - offsets[listNo];
  }
  const uint8_t* get_codes(size_t listNo) const override {
    return codes + offsets[listNo] * code_size;
  }
  const faiss::idx_t* get_ids(size_t listNo) const override {
    return ids + offsets[listNo];
  }
};

/// Read-only block-packed faiss::InvertedLists for FastScan indexes, served
/// zero-copy from the aux file's memory view like MmapInvertedLists.  The
/// FastScan scanner indexes list_size() vectors and reads
/// ceil(list_size / bbs) blocks from get_codes(); the blocks live back to back
/// in the file in list order, so only the prefix sums are held in RAM (two
/// size_t per list).  code_size is INVALID_CODE_SIZE, as in FAISS's
/// BlockInvertedLists: a list's code bytes are not list_size * code_size.
class MmapBlockInvertedLists final : public faiss::ReadOnlyInvertedLists {
  const faiss::idx_t* ids;
  const uint8_t* blocks;
  size_t blockBytes;
  size_t bbs;
  std::vector<size_t> offsets;       // prefix sums of list sizes, nlist+1
  std::vector<size_t> blockOffsets;  // prefix sums of per-list block counts, nlist+1

public:
  MmapBlockInvertedLists(size_t nlist, size_t bbs, size_t blockBytes, const int64_t* listSizes,
                         const faiss::idx_t* ids, const uint8_t* blocks)
    : faiss::ReadOnlyInvertedLists(nlist, faiss::InvertedLists::INVALID_CODE_SIZE),
      ids(ids), blocks(blocks), blockBytes(blockBytes), bbs(bbs) {
    offsets.resize(nlist + 1);
    blockOffsets.resize(nlist + 1);
    offsets[0] = blockOffsets[0] = 0;
    for (size_t i = 0; i < nlist; i++) {
      size_t n = (size_t)listSizes[i];
      offsets[i + 1] = offsets[i] + n;
      blockOffsets[i + 1] = blockOffsets[i] + (n + bbs - 1) / bbs;
    }
  }

  size_t totalSize() const noexcept { return offsets.back(); }
  size_t totalBlocks() const noexcept { return blockOffsets.back(); }

  size_t list_size(size_t listNo) const override {
    return offsets[listNo + 1] - offsets[listNo];
  }
  const uint8_t* get_codes(size_t listNo) const override {
    return blocks + blockOffsets[listNo] * blockBytes;
  }
  const faiss::idx_t* get_ids(size_t listNo) const override {
    return ids + offsets[listNo];
  }
};

/// Rank-space liveness for one segment's vector field, cached per liveDocs
/// generation: bit r is set iff the doc owning vector rank r is live, in the
/// LSB-first byte layout faiss::IDSelectorBitmap consumes, plus the exact
/// live vector cardinality so consumers never recount it.  Bits past
/// numVectors in the final byte are zero, so popcount(bits) == liveVectors.
/// `bits` points either into bytes owned by `backing` or directly at the
/// segment's liveDocs words (dense single-valued fields: valueRank == docId,
/// and the little-endian byte view of the words IS this layout); either way
/// `backing` pins the storage for as long as a query holds the bitmap.
struct RankLiveBitmap {
  const uint8_t* bits;
  size_t numBytes;
  int64_t liveVectors;
  std::shared_ptr<const void> backing;
};

/// AuxReader for kind == "vector_faiss".  Holds a deserialized faiss::Index
/// lazily decoded from the single eagerly-opened file referenced by
/// AuxIndexInfo.files(0), plus the VectorAuxMeta decoded out of
/// AuxIndexInfo.opaque_meta.
///
/// Contract (matches VectorIndexBuilder): one IVF file (IVF+RaBitQ or IVF+PQ) per segment
/// overlay.
/// Both single- and multi-valued vector fields are supported: every vector is
/// its own segment-local FAISS id, and KnnQuery maps each id back via the
/// valueRank->docId column.  The file is opened at IndexReader open time so a
/// reader can keep serving an unlinked overlay file; faiss::read_index runs on
/// first kNN use and is cached.
class VectorAuxReader : public AuxReader {
  std::string name;
  std::string field;
  std::shared_ptr<InputFile> file;
  mutable OnceFlag loadOnce;
  // Declared before faissIndex so the index is destroyed first; the index
  // never owns the lists (replace_invlists own=false).
  mutable std::unique_ptr<faiss::InvertedLists> mmapLists;
  mutable std::unique_ptr<faiss::Index> faissIndex;
  // ENGINE_IVFRABITQ: the random rotation the IVF index was built behind
  // (shared across overlays by internVectorRotation); null otherwise.
  mutable std::shared_ptr<const faiss::LinearTransform> rotation;
  VectorAuxMeta meta;
  // Cached RankLiveBitmap (built by KnnQuery).  Built once per liveDocs
  // generation - in time proportional to the segment's DELETED docs, not its
  // vectors - and shared by every query against this (segment, field): the
  // FAISS eligibility selector for unfiltered queries and the allocator's
  // live-list accounting both read the bits instead of resolving rank ->
  // doc -> liveDocs per scanned vector, and its cardinality is the
  // segment's exact live vector count.  Keyed by liveGen, so a reader
  // version with newer deletes rebuilds.
  mutable std::mutex rankLiveMutex;
  mutable uint64_t rankLiveGen = 0;
  mutable std::shared_ptr<const RankLiveBitmap> rankLive;

public:
  static constexpr std::string_view KIND = "vector_faiss";

  VectorAuxReader(std::string name, std::string field,
                  uint64_t gen, uint64_t builtCoreGen,
                  std::shared_ptr<InputFile> file,
                  const VectorAuxMeta& meta) noexcept
    : AuxReader(gen, builtCoreGen),
      name(std::move(name)), field(std::move(field)),
      file(std::move(file)), meta(meta) {}

  std::string_view getKind() const override { return KIND; }
  std::string_view getName() const override { return name; }
  std::string_view getField() const noexcept { return field; }
  int32_t getDims() const noexcept { return meta.dims; }
  int32_t getMetric() const noexcept { return meta.metric; }
  bool shouldNormalizeColumnOnCosineRescore() const noexcept {
    return meta.cosineNormalizeColumnOnRescore != 0;
  }
  int32_t getEngine() const noexcept { return meta.engine; }
  bool isFastScan() const noexcept {
    return meta.engine == VectorAuxMeta::ENGINE_IVFRABITQ_FASTSCAN;
  }
  /// Either RaBitQ engine: the index lives behind a random rotation.
  bool isRaBitQ() const noexcept {
    return meta.engine == VectorAuxMeta::ENGINE_IVFRABITQ || isFastScan();
  }
  int32_t getNList() const noexcept { return meta.nlist; }
  int32_t getPqM() const noexcept { return meta.pqM; }
  int32_t getPqBits() const noexcept { return meta.pqBits; }
  int32_t getRaBitQBits() const noexcept { return meta.rabitqBits; }
  bool scoresAreExact() const noexcept { return false; }

  /// The rotation queries must pass through before reaching getFaissIndex()
  /// (ENGINE_IVFRABITQ), or null.  Valid after getFaissIndex().
  const faiss::LinearTransform* getRotation() const noexcept { return rotation.get(); }

  // Search-time entry point: the IVF index (for ENGINE_IVFRABITQ, the index
  // behind the rotation; see getRotation).  Decode is lazy and once-only;
  // faiss::Index::search is thread-safe for concurrent readers after
  // construction.  Only the FAISS header (params + coarse quantizer + PQ
  // codebooks or rotation) is deserialized into RAM; the inverted-list
  // payloads are served zero-copy from the file's memory view via
  // MmapInvertedLists (see VectorAuxListsFooter).
  faiss::Index* getFaissIndex() const {
    callOnce(loadOnce, [this]() {
      InputStream is = file->getInputStream();
      const char* base = is.ptr();
      size_t fileBytes = (size_t)is.left();
      // Footer fields common to both list layouts, so the header checks below
      // are shared.  codeSize is the flat per-vector code size for standard
      // lists; FastScan lists have no per-vector code bytes (blocks hold the
      // codes), so its header is checked against ntotal and nlist only.
      VectorAuxListsFooter footer;
      VectorAuxBlockListsFooter blockFooter;
      if (isFastScan()) {
        blockFooter = VectorAuxBlockListsFooter::fromFileTail(base, fileBytes, name);
        footer.faissHeaderBytes = blockFooter.faissHeaderBytes;
        footer.nlist = blockFooter.nlist;
        footer.ntotal = blockFooter.ntotal;
      } else {
        footer = VectorAuxListsFooter::fromFileTail(base, fileBytes, name);
      }

      BufferIOReader io(base, (size_t)footer.faissHeaderBytes);
      std::unique_ptr<faiss::Index> idx(faiss::read_index(&io));
      if (!idx) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: read_index returned null for {}", name));
      }
      if (idx->d != meta.dims) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: dims mismatch for aux '{}': index has {}, opaque_meta says {}",
          name, (int)idx->d, (int32_t)meta.dims));
      }
      std::shared_ptr<const faiss::LinearTransform> rot;
      faiss::IndexPreTransform* pt = nullptr;
      faiss::LinearTransform* lt = nullptr;
      faiss::Index* innerIndex = idx.get();
      if (isRaBitQ()) {
        pt = dynamic_cast<faiss::IndexPreTransform*>(idx.get());
        const faiss::RaBitQuantizer* quantizer = nullptr;
        if (pt != nullptr && pt->chain.size() == 1) {
          if (isFastScan()) {
            auto* fs = dynamic_cast<faiss::IndexIVFRaBitQFastScan*>(pt->index);
            if (fs != nullptr) {
              quantizer = &fs->rabitq;
              if (fs->bbs != blockFooter.bbs) {
                throw std::runtime_error(std::format(
                  "VectorAuxReader: aux '{}' block size mismatch: index has {}, footer says {}",
                  name, fs->bbs, (int32_t)blockFooter.bbs));
              }
              if ((int64_t)fs->get_block_stride() != blockFooter.blockBytes) {
                throw std::runtime_error(std::format(
                  "VectorAuxReader: aux '{}' block stride mismatch: index has {}, footer says {}",
                  name, fs->get_block_stride(), (int64_t)blockFooter.blockBytes));
              }
            }
          } else if (auto* rq = dynamic_cast<faiss::IndexIVFRaBitQ*>(pt->index)) {
            quantizer = &rq->rabitq;
          }
        }
        if (quantizer == nullptr) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' header is not a rotated IVF+RaBitQ{} index", name,
            isFastScan() ? " FastScan" : ""));
        }
        if (quantizer->nb_bits != (size_t)meta.rabitqBits) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: RaBitQ bits mismatch for aux '{}': index has {}, opaque_meta says {}",
            name, quantizer->nb_bits, (int32_t)meta.rabitqBits));
        }
        lt = dynamic_cast<faiss::LinearTransform*>(pt->chain[0]);
        if (lt == nullptr || !lt->is_orthonormal || lt->d_in != meta.dims
            || lt->d_out != meta.dims || pt->index->d != meta.dims) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' rotation is not an orthonormal {}x{} transform",
            name, (int32_t)meta.dims, (int32_t)meta.dims));
        }
        innerIndex = pt->index;
      }
      auto* ivf = dynamic_cast<faiss::IndexIVF*>(innerIndex);
      if (ivf == nullptr) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' header is not an IVF index", name));
      }
      if (ivf->nlist != (size_t)meta.nlist) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: nlist mismatch for aux '{}': index has {}, opaque_meta says {}",
          name, ivf->nlist, (int32_t)meta.nlist));
      }
      if ((int64_t)ivf->nlist != footer.nlist
          || (!isFastScan() && (int64_t)ivf->code_size != footer.codeSize)
          || ivf->ntotal != footer.ntotal) {
        throw std::runtime_error(std::format(
          "VectorAuxReader: aux '{}' lists footer (nlist={} codeSize={} ntotal={}) "
          "does not match index header (nlist={} codeSize={} ntotal={})",
          name, (int64_t)footer.nlist, (int64_t)footer.codeSize, (int64_t)footer.ntotal,
          ivf->nlist, ivf->code_size, ivf->ntotal));
      }

      if (pt != nullptr) {
        // Validate before taking ownership away from the wrapper. The reader
        // owns the IVF index; the rotation is interned for sharing.
        pt->own_fields = false;
        std::unique_ptr<faiss::Index> inner(pt->index);
        rot = internVectorRotation(std::unique_ptr<faiss::LinearTransform>(lt));
        pt->chain.clear();
        pt->index = nullptr;
        idx = std::move(inner);
      }

      std::unique_ptr<faiss::InvertedLists> lists;
      if (isFastScan()) {
        const int64_t* sizes = (const int64_t*)(base + blockFooter.sizesOffset());
        const faiss::idx_t* listIds = (const faiss::idx_t*)(base + blockFooter.idsOffset());
        const uint8_t* blocks = (const uint8_t*)(base + blockFooter.blocksOffset());
        assert(((uintptr_t)sizes % 8) == 0 && ((uintptr_t)listIds % 8) == 0);
        for (int64_t i = 0; i < blockFooter.nlist; i++) {
          if (sizes[i] < 0 || sizes[i] > blockFooter.ntotal) {
            throw std::runtime_error(std::format(
              "VectorAuxReader: aux '{}' has invalid size {} for list {}",
              name, sizes[i], i));
          }
        }
        auto blockLists = std::make_unique<MmapBlockInvertedLists>(
          (size_t)blockFooter.nlist, (size_t)blockFooter.bbs, (size_t)blockFooter.blockBytes,
          sizes, listIds, blocks);
        if ((int64_t)blockLists->totalSize() != blockFooter.ntotal
            || (int64_t)blockLists->totalBlocks() != blockFooter.numBlocks) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' list sizes give {} vectors in {} blocks, "
            "expected {} in {}", name, blockLists->totalSize(), blockLists->totalBlocks(),
            (int64_t)blockFooter.ntotal, (int64_t)blockFooter.numBlocks));
        }
        lists = std::move(blockLists);
      } else {
        const int64_t* sizes = (const int64_t*)(base + footer.sizesOffset());
        const faiss::idx_t* listIds = (const faiss::idx_t*)(base + footer.idsOffset());
        const uint8_t* listCodes = (const uint8_t*)(base + footer.codesOffset());
        assert(((uintptr_t)sizes % 8) == 0 && ((uintptr_t)listIds % 8) == 0);
        auto mmapped = std::make_unique<MmapInvertedLists>(
          (size_t)footer.nlist, (size_t)footer.codeSize, sizes, listIds, listCodes);
        if ((int64_t)mmapped->totalSize() != footer.ntotal) {
          throw std::runtime_error(std::format(
            "VectorAuxReader: aux '{}' list sizes sum to {}, expected ntotal {}",
            name, mmapped->totalSize(), (int64_t)footer.ntotal));
        }
        lists = std::move(mmapped);
      }
      // Drops the empty ArrayInvertedLists the header deserialized with; the
      // index does not own the mmap lists (this reader does, alongside the
      // file view they point into).
      ivf->replace_invlists(lists.get(), /*own=*/false);
      mmapLists = std::move(lists);
      faissIndex = std::move(idx);
      rotation = std::move(rot);
    });
    return faissIndex.get();
  }

  /// Get-or-build the RankLiveBitmap for the given liveDocs generation.
  /// build() runs at most once per generation (under the lock; concurrent
  /// first callers wait rather than duplicate the walk) and returns a
  /// RankLiveBitmap whose backing keeps the bits valid for as long as any
  /// query holds the shared_ptr.
  template <typename Build>
  std::shared_ptr<const RankLiveBitmap> rankLiveBitmap(uint64_t liveGen,
                                                       Build&& build) const {
    std::lock_guard<std::mutex> lock(rankLiveMutex);
    if (rankLive == nullptr || rankLiveGen != liveGen) {
      rankLive = std::make_shared<const RankLiveBitmap>(build());
      rankLiveGen = liveGen;
    }
    return rankLive;
  }

  /// Open the FAISS index referenced by `info`.  Returns nullptr when the
  /// file is missing and missingFileOK is true (caller should re-parse
  /// IndexInfo and retry).
  static std::shared_ptr<VectorAuxReader> open(Directory& dir,
                                               const luxir::api::AuxIndexInfo& info,
                                               bool missingFileOK) {
    // V1 layout: exactly one file per vector aux entry.
    if (info.files.size() != 1) {
      throw std::runtime_error(std::format(
        "VectorAuxReader: expected 1 file, got {} for aux '{}'",
        info.files.size(), info.name));
    }
    std::string_view fname = info.files[0].name;

    // expectSynced=true: aux files were fsynced before the IndexInfo that
    // references them was published, same contract as segment files.
    auto file = dir.openFile(fname, /*expectSynced=*/true);
    if (file == nullptr) {
      if (missingFileOK) {
        LOG_TRACE("VectorAuxReader::open: file {} missing for aux '{}', will retry",
                  fname, info.name);
        return nullptr;
      }
      throw std::filesystem::filesystem_error(
        std::format("Missing aux index file '{}' for aux '{}'", fname, info.name),
        std::make_error_code(std::errc::no_such_file_or_directory));
    }

    VectorAuxMeta meta = VectorAuxMeta::fromBytes(std::string_view((const char*)info.opaque_meta.data(), info.opaque_meta.size()), info.name);

    // Residency rule: index data must NOT be force-resident.  IVF/IVF+PQ list
    // payloads are served zero-copy from the file's memory view via
    // MmapInvertedLists (see VectorAuxListsFooter); only the small routing
    // model (centroids + PQ codebooks or rotation) is deserialized into RAM.
    //
    // Stay-on-disk story for other index types when we add them:
    //   - HNSW: FAISS 1.14.1's IO_FLAG_MMAP_IFC can mmap both the graph
    //     adjacency (hnsw.neighbors) and the vectors (IndexFlat.codes), copying
    //     only ~12 B/vector of per-node metadata (levels/offsets) into RAM.
    //     Caveat: random-access graph traversal still churns its working
    //     set under memory pressure (the durable cost is the access pattern, not
    //     forced residency), so mmap helps HNSW less than it helps the sequential
    //     IVF / IVF+PQ list scans.
    //   - PQ standalone, NSG, NN-Descent: in-memory; same IO_FLAG_MMAP_IFC
    //     route as HNSW when they matter.
    //
    // Likely tiering once past v1: brute-force-over-column for small segments,
    // HNSW for RAM-fit mid-size, IVF + mmap lists for large.
    return std::make_shared<VectorAuxReader>(
      std::string(info.name), std::string(info.field),
      info.gen, info.built_core_gen, std::move(file), meta);
  }

private:
  /// faiss::IOReader backed by a contiguous in-memory buffer.  Our Directory
  /// implementations expose the whole file as a memory view (mmap for FSDir,
  /// owned buffer for RAMDir), so we can hand FAISS a sequential reader
  /// without copying.  faiss::read_index copies what it needs into the
  /// returned Index, so the buffer doesn't need to outlive the call.
  class BufferIOReader : public faiss::IOReader {
    const char* data;
    size_t size;
    size_t pos = 0;

  public:
    BufferIOReader(const char* d, size_t s) : data(d), size(s) {}

    size_t operator()(void* ptr, size_t itemSize, size_t nitems) override {
      if (itemSize == 0) return nitems;
      size_t avail = (size - pos) / itemSize;
      size_t toRead = std::min(nitems, avail);
      std::memcpy(ptr, data + pos, toRead * itemSize);
      pos += toRead * itemSize;
      return toRead;
    }
  };
};

} // namespace luxir
