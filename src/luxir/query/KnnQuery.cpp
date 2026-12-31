// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/KnnQuery.h"
#include "luxir/query/KnnTuning.h"

namespace luxir {

KnnQuery::Tuning KnnQuery::tuning;

void setKnnScanWindows(int64_t windowBytes, int64_t aheadBytes) {
  KnnQuery::tuning.scanWindowBytes = windowBytes;
  KnnQuery::tuning.scanAheadBytes = aheadBytes;
}

void setKnnRescoreRoundBytes(int64_t bytes) {
  KnnQuery::tuning.rescoreRoundBytes = bytes;
}

void setKnnListRoundBytes(int64_t bytes) {
  KnnQuery::tuning.listRoundBytes = bytes;
}

Query::Weight* KnnQuery::createWeight(Query::Context& context, int32_t flags,
                                      float multiplier) {
  return context.pool.make<KnnQuery::Weight>(context, *this, flags, multiplier);
}

// TieredQ images replace the column in no-rescore mode. Route these
// before planning so even a small or filtered segment cannot fall back
// to a raw scan. Older raw segments can participate in the same top-k.
std::unique_ptr<Query::Weight::PreparedWeight> KnnQuery::Weight::prepareTiered(
    Query::Weight::PrepareContext& ctx, MemPool& scratch,
    std::span<VectorAuxReader* const> overlays) {
  auto& reader = ctx.reader;
  auto fields = reader.field(query.getField());
  std::vector<float> q(query.getQueryVec().begin(), query.getQueryVec().end());
  if (query.getFieldType().metric() != VectorFieldType::METRIC_COSINE || q.empty())
    throw RequestError("TieredQ requires cosine queries");
  faiss::fvec_renorm_L2(q.size(), 1, q.data());
  std::vector<DocHit> hits;
  int k = query.getK();
  for (size_t i = 0; i < overlays.size(); i++) {
    auto& seg = reader.segments()[i];
    auto* field = fields.at(i);
    if (!field || !field->bytesColumn() || !field->numValues) continue;
    auto& pr = seg.postingsReader();
    DocsReader docs(pr, *field);
    SegV2D map;
    if (auto* bitmap = docs.bitset()) map.sel = makeValueDocSelector(scratch, *bitmap);
    auto* domain = ctx.domainPerSeg.empty() ? seg.liveDocSet() : ctx.domainPerSeg[i];
    TieredQ::Filter accept;
    if (domain) accept = [&](uint32_t rank) { return domain->get(map.resolve(rank)); };
    std::optional<TieredQ> model;
    std::optional<VectorReader> raw;
    if (field->bytesColumn()->vectorEncoding == vcodec::TIEREDQ_IMAGE) {
      if (query.getExact()) throw RequestError("exact search requires a raw vector column");
      auto bytes = pr.core().slice(field->bytesColumn()->values, PartKind::VECTORS);
      model.emplace(TieredQ::read({(const uint8_t*)bytes.data(), bytes.size()}));
    } else {
      raw.emplace(pr, *field, VectorReader::Values::DEFERRED);
      if (raw->dims() != (int)q.size() || raw->multiValued() || raw->encoding() != VectorEncoding::F32
          || !raw->unitLength()) throw RequestError("incompatible raw segment for TieredQ");
      if (overlays[i] && overlays[i]->isTieredQ()) model.emplace(overlays[i]->tieredIndex());
    }
    auto add = [&](uint32_t rank, float score) {
      if (raw) score = faiss::fvec_inner_product(q.data(), raw->vectorAtRank(rank).data(), q.size());
      offerBounded(hits, DocHit{(int32_t)i, map.resolve(rank), score}, k, betterDoc);
    };
    if (model) {
      if (model->size() != field->numValues || model->dims() != (int)q.size())
        throw SegmentCorruptError("TieredQ column shape mismatch");
      int probes = query.getNProbe() > 0 ? query.getNProbe() : 64;
      int limit = raw ? std::max(k, query.getRefineCandidates() > 0 ? query.getRefineCandidates() : 100) : k;
      for (auto [score, rank] : model->search(q.data(), limit, probes, true, true, accept)) add(rank, score);
    } else {
      for (int64_t r = 0; r < field->numValues; r++) if (!accept || accept((uint32_t)r)) add((uint32_t)r, 0);
    }
  }
  if (query.getSimilarity()) std::erase_if(hits, [&](auto h) { return h.score < query.similarityScoreFloor(); });
  if (keepsSelection(ctx)) query.selection->record(hits, overlays.size());
  std::vector<std::vector<Hit>> bySegment(overlays.size());
  for (auto h : hits) bySegment[h.segOrd].push_back({h.docId, h.score * boost});
  for (auto& group : bySegment)
    std::sort(group.begin(), group.end(), [](auto a, auto b) { return a.docId < b.docId; });
  return std::make_unique<KnnPreparedWeight>(std::move(bySegment));
}

} // namespace luxir
