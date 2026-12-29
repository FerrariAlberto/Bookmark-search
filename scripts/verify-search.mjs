import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AutoTokenizer,
  CLIPTextModelWithProjection,
  env,
  pipeline,
} from "@huggingface/transformers";
import {
  EMBEDDING_DIMS,
  MODEL_DTYPE,
  MODEL_ID,
  VISUAL_DIMS,
  VISUAL_MODEL_ID,
  chunkText,
  l2Normalize,
  meanPool,
} from "./shared.mjs";
import { keepResult, scoreDocuments } from "../src/rank.js";
import { buildBm25, splitConcepts } from "../src/tokenize.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
env.cacheDir = path.join(root, ".cache", "huggingface");
env.allowLocalModels = false;

const TEXT_CASES = [
  { query: "OpenCV heatmap 3D model", expectId: "2137065298943766818" },
  { query: "pet grooming dynamic fur", expectId: "2136403949225672767" },
  { query: "Blender manga character expressions", expectId: "2137029997928018030" },
];

const FIRE_AUTHORS = ["XorDev", "DoubleGum_", "VFX_Therapy", "TheMirzaBeig", "jettelly", "PochekuninaYana"];
const FIRE_TEXT_IDS = [
  "2098550986277023938", // XorDev fire shader
  "2072734303549862282", // DoubleGum stylized fire shader
  "2065397660119716179", // VFX_Therapy flame vfx
  "1856503488030691502", // TheMirzaBeig candle flame
  "2107002850136231948", // jettelly mesh on fire
  "2125253502029197767", // PochekuninaYana explosion
];

function sameVector(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}

async function embedStable(extractor, text) {
  let previous = Float32Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const current = Float32Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);
    if (sameVector(previous, current)) return current;
    previous = current;
  }
  return previous;
}

async function embedText(extractor, text) {
  const chunks = chunkText(text);
  const vectors = [];
  for (const chunk of chunks) vectors.push(await embedStable(extractor, chunk));
  return vectors.length === 1 ? vectors[0] : meanPool(vectors);
}

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function mentionsFire(text) {
  return /\b(fire|flame|flames|ember|embers|burn|burning|fireball)\b|🔥/i.test(text || "");
}

async function main() {
  const bookmarks = JSON.parse(await readFile(path.join(root, "data", "bookmarks.json"), "utf8"));
  const index = JSON.parse(await readFile(path.join(root, "public", "data", "search-index.json"), "utf8"));
  const embeddingFile = await readFile(path.join(root, "public", "data", "embeddings.bin"));
  const visualFile = await readFile(path.join(root, "public", "data", "visual-embeddings.bin"));
  const embeddings = new Float32Array(embeddingFile.buffer, embeddingFile.byteOffset, embeddingFile.byteLength / 4);
  const visual = new Float32Array(visualFile.buffer, visualFile.byteOffset, visualFile.byteLength / 4);

  assert(bookmarks.length === index.count, `Bookmark count ${bookmarks.length} !== index count ${index.count}`);
  assert(index.docs.length === bookmarks.length, `Index docs ${index.docs.length} !== ${bookmarks.length}`);
  assert(embeddings.length === bookmarks.length * EMBEDDING_DIMS, `Embedding buffer length ${embeddings.length}`);
  assert(visual.length === index.visualCount * VISUAL_DIMS, `Visual buffer length ${visual.length}`);
  assert(index.mediaOk + index.mediaFail === index.mediaCandidates, "Media success/fail counts do not add up");
  assert(index.vlmModel === "onnx-community/Florence-2-base-ft", `Unexpected VLM ${index.vlmModel}`);
  assert(index.captionCount > 0, "Expected visual captions in the index");
  const captionedDocs = index.docs.filter((doc) => doc.visualCaption);
  assert(captionedDocs.length === index.captionCount, "captionCount does not match docs");
  const multiFrameDocs = index.docs.filter((doc) => (doc.visualCaption || "").length > 0);
  assert(multiFrameDocs.length > 0, "Expected captioned media docs");

  for (let row = 0; row < bookmarks.length; row += 1) {
    let norm = 0;
    for (let i = 0; i < EMBEDDING_DIMS; i += 1) {
      const value = embeddings[row * EMBEDDING_DIMS + i];
      assert(Number.isFinite(value), `Non-finite text embedding at row ${row}`);
      norm += value * value;
    }
    const length = Math.sqrt(norm);
    assert(length > 0.98 && length < 1.02, `Text embedding row ${row} is not normalized`);
  }

  const extractor = await pipeline("feature-extraction", MODEL_ID, { dtype: MODEL_DTYPE });
  const tokenizer = await AutoTokenizer.from_pretrained(VISUAL_MODEL_ID);
  const clipText = await CLIPTextModelWithProjection.from_pretrained(VISUAL_MODEL_ID, { dtype: MODEL_DTYPE });
  const bm25 = buildBm25(index.docs);
  const orderedBookmarks = index.docs.map((doc) => bookmarks.find((bookmark) => bookmark.id === doc.id));

  async function embedVisual(query) {
    const clipInputs = tokenizer(query, { padding: true, truncation: true });
    const { text_embeds } = await clipText(clipInputs);
    return l2Normalize(Float32Array.from(text_embeds.data));
  }

  function rankQuery(query, queryVector, visualQueryVector, conceptVectors = [], visualConceptVectors = []) {
    const scored = scoreDocuments({
      docs: index.docs,
      bookmarks: orderedBookmarks,
      bm25,
      query,
      embeddings,
      visualEmbeddings: visual,
      queryVector,
      visualQueryVector,
      conceptVectors,
      visualConceptVectors,
      textReady: true,
      visualReady: true,
      dims: EMBEDDING_DIMS,
      visualDims: VISUAL_DIMS,
    }).filter((item) =>
      keepResult({
        keyword: item.keyword,
        ownExact: item.ownExact,
        searchExact: item.searchExact,
        tagHits: item.tagHits,
        textScore: item.textScore,
        visualScore: item.visualScore,
        hasVisual: item.hasVisual,
        textReady: true,
        visualReady: true,
        conceptHits: item.conceptHits,
      }),
    );
    scored.sort((a, b) => b.score - a.score);
    return scored;
  }

  for (const test of TEXT_CASES) {
    const queryVec = await embedText(extractor, test.query);
    const visualQuery = await embedVisual(test.query);
    const ranked = rankQuery(test.query, queryVec, visualQuery);
    const rank = ranked.findIndex((item) => item.doc.id === test.expectId) + 1;
    console.log(`Hybrid query "${test.query}" rank ${rank}`);
    assert(rank >= 1 && rank <= 8, `Expected ${test.expectId} near the top, got rank ${rank}`);
  }

  const fireText = await embedText(extractor, "fire");
  const fireVisual = await embedVisual("fire");
  const scored = rankQuery("fire", fireText, fireVisual).map((item) => ({
    id: item.doc.id,
    author: item.bookmark.author?.username,
    text: item.bookmark.text || "",
    keyword: item.keyword,
    visualScore: item.visualScore,
    tagHit: item.tagHits.length > 0 || (item.doc.visualTags || []).some((tag) => /fire|flame|ember|explosion|burn/.test(tag)),
    tags: item.doc.visualTags || [],
    score: item.score,
  }));

  console.log("\nTop fire results:");
  for (const [i, item] of scored.slice(0, 15).entries()) {
    console.log(
      `${i + 1}. @${item.author} ${item.id} score=${item.score.toFixed(3)} kw=${item.keyword.toFixed(2)} vis=${item.visualScore.toFixed(3)} tags=${item.tags.slice(0, 4).join("|")} ${item.text.slice(0, 70).replace(/\n/g, " ")}`,
    );
  }

  const topIds = new Set(scored.slice(0, 25).map((item) => item.id));
  const topAuthors = new Set(scored.slice(0, 25).map((item) => item.author));
  for (const id of FIRE_TEXT_IDS) {
    const rank = scored.findIndex((item) => item.id === id) + 1;
    console.log(`Fire text post ${id} rank ${rank}`);
    assert(rank >= 1 && rank <= 25, `Expected fire text post ${id} in top 25, got ${rank}`);
  }
  for (const author of FIRE_AUTHORS) {
    assert(topAuthors.has(author), `Expected a @${author} fire-related post in the top 25`);
  }

  const visualOnly = scored.filter(
    (item) => !mentionsFire(item.text) && (item.tagHit || item.visualScore >= 0.24),
  );
  console.log(`Visual-only fire candidates: ${visualOnly.length}`);
  assert(visualOnly.length > 0, "Expected visually matched fire posts whose text does not mention fire");
  const visualOnlyInTop = visualOnly.filter((item) => topIds.has(item.id) || scored.indexOf(item) < 40);
  console.log(
    "Visual-only examples:",
    visualOnly.slice(0, 5).map((item) => `@${item.author} ${item.id} vis=${item.visualScore.toFixed(3)} tags=${item.tags.join(",")}`),
  );
  assert(visualOnlyInTop.length > 0, "Expected at least one visual-only fire post near the top");

  const techQuery = "anime body deformation, rigging, topology";
  const concepts = splitConcepts(techQuery);
  const techText = await embedText(extractor, techQuery);
  const techVisual = await embedVisual(techQuery);
  const conceptVectors = [];
  const visualConceptVectors = [];
  for (const concept of concepts) {
    conceptVectors.push(await embedText(extractor, concept));
    visualConceptVectors.push(await embedVisual(concept));
  }
  const techRanked = rankQuery(techQuery, techText, techVisual, conceptVectors, visualConceptVectors);
  console.log(`\nTop results for "${techQuery}":`);
  for (const [i, item] of techRanked.slice(0, 10).entries()) {
    console.log(
      `${i + 1}. @${item.bookmark.author?.username} ${item.doc.id} score=${item.score.toFixed(3)} concepts=${item.conceptHits} tags=${(item.doc.visualTags || []).slice(0, 4).join("|")} ${(item.bookmark.text || "").slice(0, 80).replace(/\n/g, " ")}`,
    );
  }
  const requiredTech = [
    ["2085028399374795029", "Koi_Models"],
    ["2075203324823932936", "jettelly"],
    ["2076552870065774785", "theCGchannel"],
    ["2051050070439502175", "louisdumont"],
    ["2077770014313078951", "RotemNinyo"],
    ["2050289400618045921", "80Level"],
  ];
  const missingTech = [];
  for (const [id, author] of requiredTech) {
    const rank = techRanked.findIndex((item) => item.doc.id === id) + 1;
    const hit = techRanked[rank - 1];
    console.log(`Tech post @${author} ${id} rank ${rank} score=${hit ? hit.score.toFixed(3) : "missing"} concepts=${hit?.conceptHits ?? "-"}`);
    if (!(rank >= 1 && rank <= 10)) missingTech.push(`@${author} ${id} rank ${rank}`);
  }
  assert(missingTech.length === 0, `Expected required technical posts in the top 10: ${missingTech.join("; ")}`);
  const visualTech = techRanked.slice(0, 10).filter((item) => item.doc.visualCaption);
  assert(visualTech.length > 0, "Expected visually captioned posts in the top 10 technical results");

  console.log(
    `\nIndexed ${index.count} bookmarks; mediaOk=${index.mediaOk} mediaFail=${index.mediaFail}; visualCount=${index.visualCount}; captions=${index.captionCount}; multiFrame=${index.multiFrameCount}`,
  );
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
