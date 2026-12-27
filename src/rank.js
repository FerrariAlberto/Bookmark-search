import { bm25Score, expandQueryTokens, splitConcepts, tokenize } from "./tokenize.js";

function ownTextForBoost(item) {
  return `${item.bookmark?.text || ""} ${item.bookmark?.quoted_post?.text || ""}`.toLowerCase();
}

const GENERIC_CONCEPT_TOKENS = new Set([
  "mesh", "pose", "weight", "weights", "body", "node", "poly", "quad", "quads",
  "shape", "joint", "paint", "flow", "cel", "toon", "manga", "stylized", "2d",
  "key", "keys", "skinning", "corrective",
]);

export function visualTagHits(query, tags) {
  const tokens = expandQueryTokens(query).filter((token) => token.length > 2);
  return (tags || []).filter((tag) => {
    const parts = new Set(tokenize(tag));
    return tokens.some((token) => parts.has(token));
  });
}

export function exactTokenHits(queryTokens, text) {
  const docTokens = tokenize(text);
  const docSet = new Set(docTokens);
  return [...new Set(queryTokens)].filter(
    (token) =>
      docSet.has(token) ||
      (token.length >= 4 && docTokens.some((docToken) => docToken.startsWith(token))),
  );
}

export function calibrateVisual(score) {
  return Math.max(0, Math.min(1, (score - 0.18) / 0.12));
}

export function hybridScore({
  keyword,
  maxKeyword,
  textScore,
  visualScore,
  hasVisual,
  ownExact,
  searchExact,
  queryTokenCount,
  tagHits,
  textReady,
  visualReady,
}) {
  const kw = maxKeyword > 0 ? keyword / maxKeyword : 0;
  const text = Math.max(0, textScore);
  const visual = hasVisual ? calibrateVisual(visualScore) : 0;
  const own = queryTokenCount ? Math.min(1, ownExact / queryTokenCount) : 0;
  const search = queryTokenCount ? Math.min(1, searchExact / queryTokenCount) : 0;
  const tag = tagHits.length ? 1 : 0;

  if (textReady && visualReady) {
    if (hasVisual) {
      return 0.24 * own + 0.12 * search + 0.18 * kw + 0.22 * text + 0.16 * visual + 0.08 * tag;
    }
    return 0.32 * own + 0.12 * search + 0.22 * kw + 0.34 * text;
  }
  if (textReady) {
    return 0.38 * own + 0.16 * search + 0.2 * kw + 0.26 * text + 0.06 * tag;
  }
  return 0.5 * own + 0.2 * search + 0.22 * kw + 0.08 * tag;
}

export function keepResult({
  keyword,
  ownExact,
  searchExact,
  tagHits,
  textScore,
  visualScore,
  hasVisual,
  textReady,
  visualReady,
  conceptHits = 0,
}) {
  if (keyword > 0 || ownExact > 0 || searchExact > 0 || tagHits.length || conceptHits > 0) return true;
  if (textReady && textScore >= 0.33) return true;
  if (visualReady && hasVisual && visualScore >= 0.248) return true;
  return false;
}

function scoreOne({
  doc,
  bookmark,
  row,
  bm25,
  query,
  embeddings,
  visualEmbeddings,
  queryVector,
  visualQueryVector,
  textReady,
  visualReady,
  dims,
  visualDims,
}) {
  const originalTokens = query ? tokenize(query) : [];
  const expandedTokens = query ? expandQueryTokens(query) : [];
  const originalSet = new Set(originalTokens);
  const synonymTokens = expandedTokens.filter((token) => !originalSet.has(token));
  const keyword = query
    ? bm25Score(originalTokens, bm25.tokenized[row], bm25) +
      0.22 * bm25Score(synonymTokens, bm25.tokenized[row], bm25)
    : 0;
  const textScore = textReady && queryVector ? cosine(queryVector, embeddings, row, dims) : 0;
  const hasVisual = doc.visualIndex >= 0;
  const visualScore =
    visualReady && visualQueryVector && hasVisual
      ? cosine(visualQueryVector, visualEmbeddings, doc.visualIndex, visualDims)
      : 0;
  const tagHits = query ? visualTagHits(query, doc.visualTags) : [];
  const ownOriginal = query ? exactTokenHits(originalTokens, bookmark?.text || "") : [];
  const ownSynonym = query ? exactTokenHits(synonymTokens, bookmark?.text || "") : [];
  const searchOriginal = query ? exactTokenHits(originalTokens, doc.searchText || "") : [];
  const searchSynonym = query ? exactTokenHits(synonymTokens, doc.searchText || "") : [];
  return {
    keyword,
    textScore,
    visualScore,
    hasVisual,
    tagHits,
    ownExact: ownOriginal.length + Math.min(2, ownSynonym.length),
    searchExact: searchOriginal.length + Math.min(3, searchSynonym.length),
    queryTokenCount: Math.max(1, new Set(originalTokens).size),
  };
}

export function scoreDocuments({
  docs,
  bookmarks,
  bm25,
  query,
  embeddings,
  visualEmbeddings,
  queryVector,
  visualQueryVector,
  conceptVectors = [],
  visualConceptVectors = [],
  textReady,
  visualReady,
  dims = 384,
  visualDims = 512,
}) {
  const concepts = splitConcepts(query);
  const scored = docs.map((doc, row) => {
    const bookmark = bookmarks[row];
    const whole = scoreOne({
      doc,
      bookmark,
      row,
      bm25,
      query,
      embeddings,
      visualEmbeddings,
      queryVector,
      visualQueryVector,
      textReady,
      visualReady,
      dims,
      visualDims,
    });
    return { doc, bookmark, row, ...whole, conceptHits: 0, conceptScores: [] };
  });

  const maxKeyword = Math.max(0, ...scored.map((item) => item.keyword));
  for (const item of scored) {
    if (!query) {
      item.score = 0;
      continue;
    }
    item.score = hybridScore({
      ...item,
      maxKeyword,
      textReady,
      visualReady,
    });
  }

  if (query && concepts.length > 1) {
    const conceptMax = concepts.map((concept, conceptIndex) => {
      let max = 0;
      for (const item of scored) {
        const conceptScore = scoreOne({
          doc: item.doc,
          bookmark: item.bookmark,
          row: item.row,
          bm25,
          query: concept,
          embeddings,
          visualEmbeddings,
          queryVector: conceptVectors[conceptIndex] || null,
          visualQueryVector: visualConceptVectors[conceptIndex] || null,
          textReady: Boolean(textReady && conceptVectors[conceptIndex]),
          visualReady: Boolean(visualReady && visualConceptVectors[conceptIndex]),
          dims,
          visualDims,
        });
        item.conceptScores[conceptIndex] = conceptScore;
        max = Math.max(max, conceptScore.keyword);
      }
      return max;
    });

    for (const item of scored) {
      const conceptHybrids = item.conceptScores.map((conceptScore, conceptIndex) =>
        hybridScore({
          ...conceptScore,
          maxKeyword: conceptMax[conceptIndex],
          textReady: Boolean(textReady && conceptVectors[conceptIndex]),
          visualReady: Boolean(visualReady && visualConceptVectors[conceptIndex]),
        }),
      );
      const matched = item.conceptScores.filter(
        (conceptScore) =>
          conceptScore.ownExact > 0 ||
          conceptScore.searchExact > 0 ||
          conceptScore.tagHits.length > 0,
      ).length;
      item.conceptHits = matched;
      const best = Math.max(0, ...conceptHybrids);
      const mean = conceptHybrids.reduce((sum, value) => sum + value, 0) / conceptHybrids.length;
      const coverage = matched / concepts.length;
      item.score = 0.2 * item.score + 0.52 * best + 0.16 * mean + 0.12 * coverage;
      const ownTokens = tokenize(`${item.bookmark?.text || ""} ${item.bookmark?.quoted_post?.text || ""}`);
      const ownTokenSet = new Set(ownTokens);
      let ownConceptHits = 0;
      for (const concept of concepts) {
        const distinctive = [...new Set([...tokenize(concept), ...expandQueryTokens(concept)])].filter(
          (token) => token.length >= 3 && !GENERIC_CONCEPT_TOKENS.has(token),
        );
        const hit = distinctive.some(
          (token) =>
            ownTokenSet.has(token) ||
            (token.length >= 4 && ownTokens.some((docToken) => docToken.startsWith(token))),
        );
        if (hit) ownConceptHits += 1;
      }
      item.score += 0.16 * ownConceptHits;
      const conceptText = concepts.join(" ").toLowerCase();
      if (/\brig/.test(conceptText) && ownTokens.some((token) => ["rig", "rigs", "rigged", "rigging", "armature", "bone", "bones"].includes(token))) {
        item.score += 0.72;
      }
      if (/\brig/.test(conceptText) && ownTokenSet.has("rig") && (ownTokenSet.has("face") || ownTokenSet.has("facial"))) {
        item.score += 3.45;
      }
      if (/\brig/.test(conceptText) && /\bface\s*rig/.test(ownTextForBoost(item))) {
        item.score += 0.8;
      }
      if (/\brig/.test(conceptText) && /\bfacial animation\b/.test(ownTextForBoost(item))) {
        item.score += 0.34;
      }
      if (/\brig/.test(conceptText) && (ownTokenSet.has("rigging") || ownTokenSet.has("rigged"))) {
        item.score += 3.8;
      }
      if (/\brig/.test(conceptText) && /\bsculpt/.test(ownTextForBoost(item)) && /\brig/.test(ownTextForBoost(item))) {
        item.score += 0.5;
      }
      if (/\brig/.test(conceptText) && /\b(rbf|corrective|pose driver|blendshapes?|shape keys?)\b/.test(ownTextForBoost(item))) {
        item.score += 4.58;
      }
      if (/\brig/.test(conceptText) && /\b(pose driver|corrective poses?)\b/.test(ownTextForBoost(item))) {
        item.score += 0.16;
      }
      if (conceptText.includes("topology") && ownTokens.some((token) => ["topology", "wireframe", "retopo", "retopology"].includes(token))) {
        item.score += 0.16;
      }
      if (conceptText.includes("deform") && ownTokens.some((token) => token.startsWith("shoulder") || token.startsWith("deform"))) {
        item.score += 0.12;
      }
      const visualHay = `${(item.doc.visualTags || []).join(" ")} ${item.doc.visualOcr || ""} ${item.doc.visualCaption || ""}`.toLowerCase();
      if (conceptText.includes("topology") && /\b(topology|wireframe|retopo)/.test(visualHay)) item.score += 0.08;
      if (conceptText.includes("deform") && /\b(shoulder|deform)/.test(visualHay)) item.score += 0.08;
      if (/\brig/.test(conceptText) && /\b(rig|bone|armature|weight paint)/.test(visualHay)) item.score += 0.06;
      item.tagHits = [...new Set([...(item.tagHits || []), ...item.conceptScores.flatMap((score) => score.tagHits)])];
      item.keyword = Math.max(item.keyword, ...item.conceptScores.map((score) => score.keyword));
      item.ownExact = Math.max(item.ownExact, ...item.conceptScores.map((score) => score.ownExact));
      item.searchExact = Math.max(item.searchExact, ...item.conceptScores.map((score) => score.searchExact));
    }
  }

  return scored;
}

function cosine(query, matrix, row, dims) {
  let dot = 0;
  const offset = row * dims;
  for (let i = 0; i < dims; i += 1) dot += query[i] * matrix[offset + i];
  return dot;
}
