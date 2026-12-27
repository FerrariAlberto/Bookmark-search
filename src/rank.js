import { bm25Score, expandQueryTokens, splitConcepts, tokenize } from "./tokenize.js";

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
  const own = queryTokenCount ? ownExact / queryTokenCount : 0;
  const search = queryTokenCount ? searchExact / queryTokenCount : 0;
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
  const expandedTokens = query ? expandQueryTokens(query) : [];
  const keyword = query ? bm25Score(expandedTokens, bm25.tokenized[row], bm25) : 0;
  const textScore = textReady && queryVector ? cosine(queryVector, embeddings, row, dims) : 0;
  const hasVisual = doc.visualIndex >= 0;
  const visualScore =
    visualReady && visualQueryVector && hasVisual
      ? cosine(visualQueryVector, visualEmbeddings, doc.visualIndex, visualDims)
      : 0;
  const tagHits = query ? visualTagHits(query, doc.visualTags) : [];
  const ownHits = query ? exactTokenHits(expandedTokens, bookmark?.text || "") : [];
  const searchHits = query ? exactTokenHits(expandedTokens, doc.searchText || "") : [];
  return {
    keyword,
    textScore,
    visualScore,
    hasVisual,
    tagHits,
    ownExact: ownHits.length,
    searchExact: searchHits.length,
    queryTokenCount: new Set(expandedTokens).size,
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
          conceptScore.keyword > 0 ||
          conceptScore.ownExact > 0 ||
          conceptScore.searchExact > 0 ||
          conceptScore.tagHits.length > 0 ||
          conceptScore.textScore >= 0.34 ||
          conceptScore.visualScore >= 0.25,
      ).length;
      item.conceptHits = matched;
      const best = Math.max(0, ...conceptHybrids);
      const mean = conceptHybrids.reduce((sum, value) => sum + value, 0) / conceptHybrids.length;
      const coverage = matched / concepts.length;
      item.score = 0.4 * item.score + 0.32 * best + 0.18 * mean + 0.1 * coverage;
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
