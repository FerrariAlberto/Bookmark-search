import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile, copyFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { env, pipeline } from "@huggingface/transformers";
import {
  EMBEDDING_DIMS,
  INDEX_VERSION,
  MODEL_DTYPE,
  MODEL_ID,
  bookmarkSearchText,
  chunkText,
  detectLanguage,
  detectTopics,
  meanPool,
  mediaFlags,
} from "./shared.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sourcePath = path.join(root, "data", "bookmarks.json");
const publicDataDir = path.join(root, "public", "data");
const cacheDir = path.join(root, ".cache", "huggingface");

env.cacheDir = cacheDir;
env.allowLocalModels = false;
if (env.backends?.onnx) {
  env.backends.onnx.intraOpNumThreads = 1;
  env.backends.onnx.interOpNumThreads = 1;
}

function sha256(buffer) {
  return createHash("sha256").update(buffer).digest("hex");
}

function sameVector(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

async function embedOnce(extractor, text) {
  const output = await extractor(text, { pooling: "mean", normalize: true });
  const data = Float32Array.from(output.data);
  if (data.length !== EMBEDDING_DIMS) {
    throw new Error(`Unexpected embedding size ${data.length} for chunk`);
  }
  return data;
}

async function embedStable(extractor, text) {
  let previous = await embedOnce(extractor, text);
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const current = await embedOnce(extractor, text);
    if (sameVector(previous, current)) return current;
    previous = current;
  }
  return previous;
}

async function embedChunks(extractor, text) {
  const chunks = chunkText(text);
  const vectors = [];
  for (const chunk of chunks) {
    vectors.push(await embedStable(extractor, chunk));
  }
  return vectors.length === 1 ? vectors[0] : meanPool(vectors);
}

async function main() {
  const sourceBuffer = await readFile(sourcePath);
  const bookmarks = JSON.parse(sourceBuffer.toString("utf8"));
  if (!Array.isArray(bookmarks) || bookmarks.length === 0) {
    throw new Error("data/bookmarks.json must be a non-empty array");
  }

  const ids = new Set();
  for (const bookmark of bookmarks) {
    if (!bookmark?.id || !bookmark?.url || !bookmark?.text) {
      throw new Error(`Bookmark missing required fields: ${JSON.stringify(bookmark?.id)}`);
    }
    if (ids.has(bookmark.id)) throw new Error(`Duplicate bookmark id ${bookmark.id}`);
    ids.add(bookmark.id);
  }

  console.log(`Loading ${MODEL_ID} (${MODEL_DTYPE})…`);
  const extractor = await pipeline("feature-extraction", MODEL_ID, {
    dtype: MODEL_DTYPE,
  });

  const docs = [];
  const matrix = new Float32Array(bookmarks.length * EMBEDDING_DIMS);

  for (let i = 0; i < bookmarks.length; i += 1) {
    const bookmark = bookmarks[i];
    const searchText = bookmarkSearchText(bookmark);
    const embedding = await embedChunks(extractor, searchText);
    matrix.set(embedding, i * EMBEDDING_DIMS);
    const flags = mediaFlags(bookmark);
    docs.push({
      id: bookmark.id,
      lang: detectLanguage(bookmark.text || ""),
      topics: detectTopics(searchText),
      searchText,
      ...flags,
    });
    if ((i + 1) % 10 === 0 || i === bookmarks.length - 1) {
      console.log(`Embedded ${i + 1}/${bookmarks.length}`);
    }
  }

  await mkdir(publicDataDir, { recursive: true });
  await copyFile(sourcePath, path.join(publicDataDir, "bookmarks.json"));

  const embeddingsBuffer = Buffer.from(matrix.buffer, matrix.byteOffset, matrix.byteLength);
  await writeFile(path.join(publicDataDir, "embeddings.bin"), embeddingsBuffer);

  const index = {
    version: INDEX_VERSION,
    model: MODEL_ID,
    dtype: MODEL_DTYPE,
    dims: EMBEDDING_DIMS,
    pooling: "mean",
    normalize: true,
    chunkChars: 240,
    chunkOverlap: 50,
    count: bookmarks.length,
    sourceSha256: sha256(sourceBuffer),
    embeddingsSha256: sha256(embeddingsBuffer),
    docs,
  };
  await writeFile(path.join(publicDataDir, "search-index.json"), `${JSON.stringify(index)}\n`);

  console.log(`Wrote index for ${bookmarks.length} bookmarks`);
  console.log(`sourceSha256=${index.sourceSha256}`);
  console.log(`embeddingsSha256=${index.embeddingsSha256}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
