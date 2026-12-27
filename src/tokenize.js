const TOKEN_RE = /[\p{Script=Latin}\p{N}]+|[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;
const CJK_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;

export function tokenize(text) {
  const value = (text || "").toLowerCase();
  const tokens = [];
  for (const match of value.matchAll(TOKEN_RE)) {
    const token = match[0];
    tokens.push(token);
    if (CJK_RE.test(token)) {
      const chars = [...token];
      for (let i = 0; i < chars.length; i += 1) {
        tokens.push(chars[i]);
        if (i < chars.length - 1) tokens.push(chars[i] + chars[i + 1]);
      }
    }
  }
  return tokens;
}

export function uniqueTokens(text) {
  return [...new Set(tokenize(text))];
}

function editDistanceAtMost1(a, b) {
  if (a === b) return true;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  let i = 0;
  let j = 0;
  let edits = 0;
  while (i < la && j < lb) {
    if (a[i] === b[j]) {
      i += 1;
      j += 1;
      continue;
    }
    edits += 1;
    if (edits > 1) return false;
    if (la > lb) i += 1;
    else if (lb > la) j += 1;
    else {
      i += 1;
      j += 1;
    }
  }
  return edits + (la - i) + (lb - j) <= 1;
}

export function buildBm25(docs) {
  const tokenized = docs.map((doc) => tokenize(doc.searchText));
  const df = new Map();
  for (const tokens of tokenized) {
    for (const token of new Set(tokens)) {
      df.set(token, (df.get(token) || 0) + 1);
    }
  }
  const avgdl = tokenized.reduce((sum, tokens) => sum + tokens.length, 0) / (tokenized.length || 1);
  return { tokenized, df, avgdl, n: docs.length, vocab: [...df.keys()] };
}

export function bm25Score(queryTokens, docTokens, stats, k1 = 1.4, b = 0.75) {
  if (!queryTokens.length) return 0;
  const tf = new Map();
  for (const token of docTokens) tf.set(token, (tf.get(token) || 0) + 1);
  let score = 0;
  const dl = docTokens.length || 1;
  for (const token of new Set(queryTokens)) {
    let freq = tf.get(token) || 0;
    let df = stats.df.get(token) || 0;
    if (!freq && token.length >= 4) {
      for (const candidate of tf.keys()) {
        if (candidate.length >= 4 && editDistanceAtMost1(token, candidate)) {
          freq = Math.max(freq, 0.6);
          df = Math.max(df, stats.df.get(candidate) || 1);
          break;
        }
      }
    }
    if (!freq && token.length >= 3) {
      for (const candidate of tf.keys()) {
        if (candidate.includes(token) || (token.includes(candidate) && candidate.length >= 3)) {
          freq = Math.max(freq, 0.75);
          df = Math.max(df, stats.df.get(candidate) || 1);
          break;
        }
      }
    }
    if (!freq) continue;
    const idf = Math.log(1 + (stats.n - df + 0.5) / (df + 0.5));
    score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (dl / stats.avgdl))));
  }
  return score;
}

export function keywordReasons(query, searchText) {
  const q = uniqueTokens(query).filter((token) => token.length > 1);
  const hay = (searchText || "").toLowerCase();
  return q.filter((token) => hay.includes(token)).slice(0, 3);
}
