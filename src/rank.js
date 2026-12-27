import { bm25Score, expandQueryTokens, tokenize } from "./tokenize.js";

export function visualTagHits(query, tags) {
  const tokens = tokenize(query).filter((token) => token.length > 2);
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
      return 0.26 * own + 0.10 * search + 0.16 * kw + 0.24 * text + 0.18 * visual + 0.06 * tag;
    }
    return 0.34 * own + 0.10 * search + 0.20 * kw + 0.36 * text;
  }
  if (textReady) {
    return 0.42 * own + 0.14 * search + 0.18 * kw + 0.26 * text + 0.06 * tag;
  }
  return 0.58 * own + 0.18 * search + 0.18 * kw + 0.06 * tag;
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
}) {
  if (keyword > 0 || ownExact > 0 || searchExact > 0 || tagHits.length) return true;
  if (textReady && textScore >= 0.33) return true;
  if (visualReady && hasVisual && visualScore >= 0.248) return true;
  return false;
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
  textReady,
  visualReady,
  dims = 384,
  visualDims = 512,
}) {
  const queryTokens = tokenize(query);
  const expandedTokens = query ? expandQueryTokens(query) : [];
  const scored = docs.map((doc, row) => {
    const bookmark = bookmarks[row];
    const keyword = query ? bm25Score(expandedTokens, bm25.tokenized[row], bm25) : 0;
    const textScore =
      textReady && queryVector ? cosine(queryVector, embeddings, row, dims) : 0;
    const hasVisual = doc.visualIndex >= 0;
    const visualScore =
      visualReady && visualQueryVector && hasVisual
        ? cosine(visualQueryVector, visualEmbeddings, doc.visualIndex, visualDims)
        : 0;
    const tagHits = query ? visualTagHits(query, doc.visualTags) : [];
    const ownHits = query ? exactTokenHits(expandedTokens, bookmark?.text || "") : [];
    const searchHits = query ? exactTokenHits(expandedTokens, doc.searchText || "") : [];
    return {
      doc,
      bookmark,
      row,
      keyword,
      textScore,
      visualScore,
      hasVisual,
      tagHits,
      ownExact: ownHits.length,
      searchExact: searchHits.length,
    };
  });

  const maxKeyword = Math.max(0, ...scored.map((item) => item.keyword));
  for (const item of scored) {
    if (!query) {
      item.score = 0;
      continue;
    }
    item.score = hybridScore({
      keyword: item.keyword,
      maxKeyword,
      textScore: item.textScore,
      visualScore: item.visualScore,
      hasVisual: item.hasVisual,
      ownExact: item.ownExact,
      searchExact: item.searchExact,
      queryTokenCount: new Set(expandedTokens).size,
      tagHits: item.tagHits,
      textReady,
      visualReady,
    });
  }
  return scored;
}

function cosine(query, matrix, row, dims) {
  let dot = 0;
  const offset = row * dims;
  for (let i = 0; i < dims; i += 1) dot += query[i] * matrix[offset + i];
  return dot;
}
