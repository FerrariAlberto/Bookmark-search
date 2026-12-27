import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { env, pipeline } from "@huggingface/transformers";
import {
  EMBEDDING_DIMS,
  MODEL_DTYPE,
  MODEL_ID,
  chunkText,
  meanPool,
} from "./shared.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
env.cacheDir = path.join(root, ".cache", "huggingface");
env.allowLocalModels = false;
if (env.backends?.onnx) {
  env.backends.onnx.intraOpNumThreads = 1;
  env.backends.onnx.interOpNumThreads = 1;
}

const CASES = [
  {
    query: "OpenCV heatmap 3D model",
    expectId: "2137065298943766818",
    note: "Korean OpenCV heatmap 3D post",
  },
  {
    query: "pet grooming dynamic fur",
    expectId: "2136403949225672767",
    note: "Chinese pet salon dynamic fur post",
  },
  {
    query: "Blender manga character expressions",
    expectId: "2137029997928018030",
    note: "Japanese Blender manga expressions post",
  },
  {
    query: "mappa di calore OpenCV modello 3D",
    expectId: "2137065298943766818",
    note: "Italian query for Korean OpenCV post",
  },
  {
    query: "toelettatura animali pelo dinamico",
    expectId: "2136403949225672767",
    note: "Italian query for Chinese pet grooming post",
  },
];

function cosine(a, b, offset) {
  let dot = 0;
  for (let i = 0; i < EMBEDDING_DIMS; i += 1) dot += a[i] * b[offset + i];
  return dot;
}

function sameVector(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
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
  for (const chunk of chunks) {
    vectors.push(await embedStable(extractor, chunk));
  }
  return vectors.length === 1 ? vectors[0] : meanPool(vectors);
}

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

async function main() {
  const bookmarks = JSON.parse(await readFile(path.join(root, "data", "bookmarks.json"), "utf8"));
  const index = JSON.parse(await readFile(path.join(root, "public", "data", "search-index.json"), "utf8"));
  const embeddingFile = await readFile(path.join(root, "public", "data", "embeddings.bin"));
  const embeddings = new Float32Array(
    embeddingFile.buffer,
    embeddingFile.byteOffset,
    embeddingFile.byteLength / 4,
  );

  assert(bookmarks.length === 99, `Expected 99 bookmarks, found ${bookmarks.length}`);
  assert(index.count === 99, `Index count ${index.count} !== 99`);
  assert(index.docs.length === 99, `Index docs ${index.docs.length} !== 99`);
  assert(index.dims === EMBEDDING_DIMS, `Unexpected dims ${index.dims}`);
  assert(index.model === MODEL_ID, `Unexpected model ${index.model}`);
  assert(index.dtype === MODEL_DTYPE, `Unexpected dtype ${index.dtype}`);
  assert(embeddings.length === 99 * EMBEDDING_DIMS, `Embedding buffer length ${embeddings.length}`);

  const idToRow = new Map(index.docs.map((doc, i) => [doc.id, i]));
  for (const bookmark of bookmarks) {
    assert(idToRow.has(bookmark.id), `Missing index row for ${bookmark.id}`);
  }

  for (let row = 0; row < 99; row += 1) {
    const offset = row * EMBEDDING_DIMS;
    let norm = 0;
    let finite = true;
    for (let i = 0; i < EMBEDDING_DIMS; i += 1) {
      const value = embeddings[offset + i];
      if (!Number.isFinite(value)) finite = false;
      norm += value * value;
    }
    assert(finite, `Non-finite embedding at row ${row}`);
    const length = Math.sqrt(norm);
    assert(length > 0.98 && length < 1.02, `Embedding row ${row} is not L2-normalized (||v||=${length})`);
  }

  const extractor = await pipeline("feature-extraction", MODEL_ID, { dtype: MODEL_DTYPE });
  let failed = 0;

  for (const test of CASES) {
    const queryVec = await embedText(extractor, test.query);
    const ranked = index.docs
      .map((doc, row) => ({
        id: doc.id,
        score: cosine(queryVec, embeddings, row * EMBEDDING_DIMS),
        preview: doc.searchText.slice(0, 80),
      }))
      .sort((a, b) => b.score - a.score);

    const rank = ranked.findIndex((item) => item.id === test.expectId) + 1;
    const top = ranked.slice(0, 5).map((item, i) => `  ${i + 1}. ${item.id} ${item.score.toFixed(3)} ${item.preview}`);
    console.log(`\nQuery: ${test.query}`);
    console.log(`Expect: ${test.expectId} (${test.note})`);
    console.log(`Rank: ${rank}`);
    console.log(top.join("\n"));
    if (rank < 1 || rank > 5) {
      failed += 1;
      console.error(`FAIL: expected ${test.expectId} in top 5, got rank ${rank}`);
    } else {
      console.log("PASS");
    }
  }

  if (failed) {
    throw new Error(`${failed} semantic verification case(s) failed`);
  }
  console.log("\nAll 99 embeddings valid; cross-lingual queries ranked expected bookmarks in the top 5.");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
