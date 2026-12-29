import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile, copyFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AutoProcessor,
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  RawImage,
  env,
  pipeline,
} from "@huggingface/transformers";
import {
  EMBEDDING_DIMS,
  INDEX_VERSION,
  MODEL_DTYPE,
  MODEL_ID,
  VISUAL_DIMS,
  VISUAL_MODEL_ID,
  VLM_MODEL_ID,
  bookmarkSearchText,
  chunkText,
  detectLanguage,
  detectTopics,
  l2Normalize,
  meanPool,
  mediaFlags,
  mediaSampleKey,
} from "./shared.mjs";
import { sampleBookmarkMedia } from "./media-sample.mjs";
import { captionImage, loadVlm, mergeOcr, synthesizeCaption } from "./vlm.mjs";
import { VISUAL_VOCAB, visualPrompt } from "./visual-vocab.mjs";
import { buildAgentFiles } from "./build-agent-files.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sourcePath = path.join(root, "data", "bookmarks.json");
const publicDataDir = path.join(root, "public", "data");
const cacheDir = path.join(root, ".cache", "huggingface");
const indexCacheDir = path.join(root, ".cache", "index");
const committedCacheDir = path.join(root, "data", "index-cache");

env.cacheDir = cacheDir;
env.allowLocalModels = false;

function sha256(value) {
  return createHash("sha256").update(value).digest("hex");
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
  for (const chunk of chunks) vectors.push(await embedStable(extractor, chunk));
  return vectors.length === 1 ? vectors[0] : meanPool(vectors);
}

async function readJson(file, fallback) {
  try {
    return JSON.parse(await readFile(file, "utf8"));
  } catch {
    return fallback;
  }
}

async function loadCache() {
  const local = await readJson(path.join(indexCacheDir, "manifest.json"), null);
  if (local?.entries && local.version === INDEX_VERSION) return local;
  const committed = await readJson(path.join(committedCacheDir, "manifest.json"), null);
  if (committed?.entries && committed.version === INDEX_VERSION) {
    await mkdir(indexCacheDir, { recursive: true });
    await writeFile(path.join(indexCacheDir, "manifest.json"), `${JSON.stringify(committed)}\n`);
    try {
      await copyFile(path.join(committedCacheDir, "text.bin"), path.join(indexCacheDir, "text.bin"));
    } catch {}
    try {
      await copyFile(path.join(committedCacheDir, "visual.bin"), path.join(indexCacheDir, "visual.bin"));
    } catch {}
    return committed;
  }
  return { version: INDEX_VERSION, entries: {} };
}

function bufferToMatrix(buffer) {
  if (!buffer?.length) return new Float32Array(0);
  return new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4);
}

async function loadBin(dir, name) {
  try {
    return await readFile(path.join(dir, name));
  } catch {
    try {
      return await readFile(path.join(committedCacheDir, name));
    } catch {
      return Buffer.alloc(0);
    }
  }
}

function pickVisualTags(scores) {
  const ranked = scores
    .map((score, index) => ({ label: VISUAL_VOCAB[index], score }))
    .sort((a, b) => b.score - a.score);
  const best = ranked[0]?.score || 0;
  const kept = ranked
    .filter((item, index) => index < 3 || (item.score >= 0.2 && item.score >= best - 0.035))
    .slice(0, 8)
    .filter((item) => item.score >= 0.18);
  return kept.map((item) => item.label);
}

async function embedClipText(tokenizer, textModel, texts) {
  const vectors = [];
  for (const text of texts) {
    const inputs = tokenizer(text, { padding: true, truncation: true });
    const { text_embeds } = await textModel(inputs);
    vectors.push(l2Normalize(Float32Array.from(text_embeds.data)));
  }
  return vectors;
}

function poolVectors(vectors) {
  return meanPool(vectors);
}

async function main() {
  const started = Date.now();
  const sourceBuffer = await readFile(sourcePath);
  const bookmarks = JSON.parse(sourceBuffer.toString("utf8"));
  if (!Array.isArray(bookmarks) || bookmarks.length === 0) {
    throw new Error("data/bookmarks.json must be a non-empty array");
  }

  const ids = new Set();
  for (const bookmark of bookmarks) {
    if (!bookmark?.id || !bookmark?.url || typeof bookmark.text !== "string") {
      throw new Error(`Bookmark missing required fields: ${JSON.stringify(bookmark?.id)}`);
    }
    if (ids.has(bookmark.id)) throw new Error(`Duplicate bookmark id ${bookmark.id}`);
    ids.add(bookmark.id);
  }

  const cache = await loadCache();
  const textCacheBuf = await loadBin(indexCacheDir, "text.bin");
  const visualCacheBuf = await loadBin(indexCacheDir, "visual.bin");
  const textCache = bufferToMatrix(textCacheBuf);
  const visualCache = bufferToMatrix(visualCacheBuf);

  const mediaJobs = [];
  let mediaCandidates = 0;
  let visualHits = 0;
  let visualMisses = 0;
  for (const bookmark of bookmarks) {
    if (!bookmark.media?.length) continue;
    mediaCandidates += 1;
    const mediaHash = sha256(`${INDEX_VERSION}:${mediaSampleKey(bookmark)}`);
    const cached = cache.entries[bookmark.id];
    const reusable =
      cached?.mediaHash === mediaHash &&
      cached.visualOk &&
      Number.isInteger(cached.visualIndex) &&
      typeof cached.visualCaption === "string" &&
      typeof cached.visualOcr === "string";
    if (reusable) visualHits += 1;
    else {
      visualMisses += 1;
      mediaJobs.push({ bookmark, mediaHash });
    }
  }

  const partialPath = path.join(indexCacheDir, "visual-partial.json");
  const partial = await readJson(partialPath, { version: INDEX_VERSION, entries: {} });
  const visualUpdates = new Map();
  if (partial?.version === INDEX_VERSION && partial.entries) {
    for (const job of mediaJobs) {
      const saved = partial.entries[job.bookmark.id];
      if (saved?.mediaHash === job.mediaHash && typeof saved.visualCaption === "string") {
        visualUpdates.set(job.bookmark.id, {
          ...saved,
          visual: saved.visual ? Float32Array.from(saved.visual) : null,
        });
      }
    }
  }
  const remainingJobs = mediaJobs.filter((job) => !visualUpdates.has(job.bookmark.id));
  visualMisses = remainingJobs.length;
  visualHits += mediaJobs.length - remainingJobs.length;

  console.log(`Media candidates: ${mediaCandidates}; visual cache hits: ${visualHits}; to process: ${visualMisses}`);

  let captioned = 0;
  let multiFrame = 0;

  if (remainingJobs.length > 0) {
    console.log(`Loading ${VISUAL_MODEL_ID} (${MODEL_DTYPE})…`);
    const processor = await AutoProcessor.from_pretrained(VISUAL_MODEL_ID);
    const vision = await CLIPVisionModelWithProjection.from_pretrained(VISUAL_MODEL_ID, { dtype: MODEL_DTYPE });
    const tokenizer = await AutoTokenizer.from_pretrained(VISUAL_MODEL_ID);
    const textModel = await CLIPTextModelWithProjection.from_pretrained(VISUAL_MODEL_ID, { dtype: MODEL_DTYPE });
    const vocabVectors = await embedClipText(
      tokenizer,
      textModel,
      VISUAL_VOCAB.map((label) => visualPrompt(label)),
    );
    console.log(`Loading ${VLM_MODEL_ID}…`);
    await loadVlm();

    const visualStarted = Date.now();
    let processed = 0;
    const sampleSafe = (bookmark) => sampleBookmarkMedia(bookmark).catch(() => []);
    let prefetch = remainingJobs[0] ? sampleSafe(remainingJobs[0].bookmark) : null;
    for (let jobIndex = 0; jobIndex < remainingJobs.length; jobIndex += 1) {
      const job = remainingJobs[jobIndex];
      processed += 1;
      let frames = [];
      try {
        frames = await prefetch;
      } catch {
        frames = [];
      }
      prefetch = remainingJobs[jobIndex + 1] ? sampleSafe(remainingJobs[jobIndex + 1].bookmark) : null;
      if (!frames.length) {
        visualUpdates.set(job.bookmark.id, {
          mediaHash: job.mediaHash,
          visualOk: false,
          visualTags: [],
          visualCaption: "",
          visualOcr: "",
          frameCount: 0,
          visual: null,
        });
      } else {
        try {
          const frameVectors = [];
          const frameScores = [];
          const captions = [];
          for (const frame of frames) {
            const image = await RawImage.fromBlob(new Blob([frame.bytes]));
            const inputs = await processor(image);
            const { image_embeds } = await vision(inputs);
            const visual = l2Normalize(Float32Array.from(image_embeds.data));
            if (visual.length !== VISUAL_DIMS) throw new Error(`bad visual dims ${visual.length}`);
            frameVectors.push(visual);
            frameScores.push(
              vocabVectors.map((vocab) => {
                let dot = 0;
                for (let i = 0; i < VISUAL_DIMS; i += 1) dot += visual[i] * vocab[i];
                return dot;
              }),
            );
            captions.push(await captionImage(frame.bytes));
          }
          const pooledScores = VISUAL_VOCAB.map((_, vocabIndex) =>
            Math.max(...frameScores.map((scores) => scores[vocabIndex])),
          );
          const visualTags = pickVisualTags(pooledScores);
          const visualCaption = synthesizeCaption(captions, visualTags);
          const visualOcr = "";
          if (visualCaption) captioned += 1;
          if (frames.length > 1) multiFrame += 1;
          visualUpdates.set(job.bookmark.id, {
            mediaHash: job.mediaHash,
            visualOk: true,
            visualTags,
            visualCaption,
            visualOcr,
            frameCount: frames.length,
            visual: poolVectors(frameVectors),
          });
        } catch (error) {
          visualUpdates.set(job.bookmark.id, {
            mediaHash: job.mediaHash,
            visualOk: false,
            visualTags: [],
            visualCaption: "",
            visualOcr: "",
            frameCount: 0,
            visual: null,
          });
        }
      }
      if (processed % 5 === 0 || processed === remainingJobs.length) {
        const elapsed = ((Date.now() - visualStarted) / 1000).toFixed(1);
        console.log(`Visual indexed ${processed}/${remainingJobs.length} elapsedSec=${elapsed}`);
        const serializable = {};
        for (const [id, entry] of visualUpdates) {
          serializable[id] = {
            ...entry,
            visual: entry.visual ? Array.from(entry.visual) : null,
          };
        }
        await mkdir(indexCacheDir, { recursive: true });
        await writeFile(partialPath, `${JSON.stringify({ version: INDEX_VERSION, entries: serializable })}\n`);
      }
    }
  }

  let mediaOk = 0;
  let mediaFail = 0;
  let captionCount = 0;
  let multiFrameCount = 0;
  for (const bookmark of bookmarks) {
    if (!bookmark.media?.length) continue;
    const update = visualUpdates.get(bookmark.id);
    const cached = cache.entries[bookmark.id];
    const ok = update ? update.visualOk : Boolean(cached?.visualOk);
    if (ok) mediaOk += 1;
    else mediaFail += 1;
    const caption = update ? update.visualCaption : cached?.visualCaption || "";
    const frames = update ? update.frameCount : cached?.frameCount || 0;
    if (caption) captionCount += 1;
    if (frames > 1) multiFrameCount += 1;
  }

  const textJobs = [];
  let textHits = 0;
  const prepared = bookmarks.map((bookmark) => {
    const update = visualUpdates.get(bookmark.id);
    const cached = cache.entries[bookmark.id];
    const visualTags = update ? update.visualTags : cached?.visualTags || [];
    const visualCaption = update ? update.visualCaption : cached?.visualCaption || "";
    const visualOcr = mergeOcr([update ? update.visualOcr : cached?.visualOcr || ""]);
    const searchBookmark = {
      ...bookmark,
      visual_tags: visualTags,
      visual_caption: visualCaption,
      visual_ocr: visualOcr,
    };
    const searchText = bookmarkSearchText(searchBookmark);
    const textHash = sha256(searchText);
    const mediaHash = bookmark.media?.length ? sha256(`${INDEX_VERSION}:${mediaSampleKey(bookmark)}`) : "";
    const reuseText =
      cached?.textHash === textHash &&
      Number.isInteger(cached.textIndex) &&
      cached.textIndex >= 0 &&
      (cached.textIndex + 1) * EMBEDDING_DIMS <= textCache.length;
    if (reuseText) textHits += 1;
    else textJobs.push(bookmark.id);
    return {
      bookmark,
      visualTags,
      visualCaption,
      visualOcr,
      searchText,
      textHash,
      mediaHash,
      reuseText,
      cached,
      update,
    };
  });

  console.log(`Text cache hits: ${textHits}; to embed: ${textJobs.length}`);

  let extractor = null;
  if (textJobs.length) {
    console.log(`Loading ${MODEL_ID} (${MODEL_DTYPE})…`);
    extractor = await pipeline("feature-extraction", MODEL_ID, { dtype: MODEL_DTYPE });
  }

  const docs = [];
  const textMatrix = new Float32Array(bookmarks.length * EMBEDDING_DIMS);
  const visualRows = [];
  const nextCache = {
    version: INDEX_VERSION,
    model: MODEL_ID,
    visualModel: VISUAL_MODEL_ID,
    vlmModel: VLM_MODEL_ID,
    entries: {},
  };

  for (let i = 0; i < prepared.length; i += 1) {
    const item = prepared[i];
    let textVec;
    if (item.reuseText) {
      textVec = textCache.subarray(item.cached.textIndex * EMBEDDING_DIMS, (item.cached.textIndex + 1) * EMBEDDING_DIMS);
    } else {
      textVec = await embedChunks(extractor, item.searchText);
    }
    textMatrix.set(textVec, i * EMBEDDING_DIMS);

    let visualIndex = -1;
    let visualOk = false;
    let visualVec = null;
    if (item.update) {
      visualOk = item.update.visualOk;
      visualVec = item.update.visual;
    } else if (item.cached?.visualOk && Number.isInteger(item.cached.visualIndex) && item.cached.visualIndex >= 0) {
      visualOk = true;
      visualVec = visualCache.subarray(
        item.cached.visualIndex * VISUAL_DIMS,
        (item.cached.visualIndex + 1) * VISUAL_DIMS,
      );
    }
    if (visualOk && visualVec) {
      visualIndex = visualRows.length;
      visualRows.push(visualVec);
    }

    const flags = mediaFlags(item.bookmark);
    docs.push({
      id: item.bookmark.id,
      lang: detectLanguage(item.bookmark.text || ""),
      topics: detectTopics(item.searchText),
      searchText: item.searchText,
      visualTags: item.visualTags,
      visualCaption: item.visualCaption,
      visualOcr: item.visualOcr,
      visualIndex,
      ...flags,
    });

    nextCache.entries[item.bookmark.id] = {
      textHash: item.textHash,
      mediaHash: item.mediaHash,
      textIndex: i,
      visualIndex,
      visualOk,
      visualTags: item.visualTags,
      visualCaption: item.visualCaption,
      visualOcr: item.visualOcr,
      frameCount: item.update ? item.update.frameCount : item.cached?.frameCount || 0,
    };

    if ((i + 1) % 50 === 0 || i === prepared.length - 1) {
      console.log(`Prepared ${i + 1}/${prepared.length}`);
    }
  }

  const visualMatrix = new Float32Array(visualRows.length * VISUAL_DIMS);
  visualRows.forEach((vector, index) => visualMatrix.set(vector, index * VISUAL_DIMS));

  await mkdir(publicDataDir, { recursive: true });
  await mkdir(indexCacheDir, { recursive: true });
  await mkdir(committedCacheDir, { recursive: true });
  await copyFile(sourcePath, path.join(publicDataDir, "bookmarks.json"));

  const embeddingsBuffer = Buffer.from(textMatrix.buffer, textMatrix.byteOffset, textMatrix.byteLength);
  const visualBuffer = Buffer.from(visualMatrix.buffer, visualMatrix.byteOffset, visualMatrix.byteLength);
  await writeFile(path.join(publicDataDir, "embeddings.bin"), embeddingsBuffer);
  await writeFile(path.join(publicDataDir, "visual-embeddings.bin"), visualBuffer);

  const index = {
    version: INDEX_VERSION,
    model: MODEL_ID,
    visualModel: VISUAL_MODEL_ID,
    vlmModel: VLM_MODEL_ID,
    dtype: MODEL_DTYPE,
    dims: EMBEDDING_DIMS,
    visualDims: VISUAL_DIMS,
    pooling: "mean",
    normalize: true,
    chunkChars: 240,
    chunkOverlap: 50,
    count: bookmarks.length,
    mediaCandidates,
    mediaOk,
    mediaFail,
    visualCount: visualRows.length,
    captionCount,
    multiFrameCount,
    sourceSha256: sha256(sourceBuffer),
    embeddingsSha256: sha256(embeddingsBuffer),
    visualSha256: sha256(visualBuffer),
    docs,
  };
  await writeFile(path.join(publicDataDir, "search-index.json"), `${JSON.stringify(index)}\n`);

  const manifestText = `${JSON.stringify(nextCache)}\n`;
  await writeFile(path.join(indexCacheDir, "manifest.json"), manifestText);
  await writeFile(path.join(indexCacheDir, "text.bin"), embeddingsBuffer);
  await writeFile(path.join(indexCacheDir, "visual.bin"), visualBuffer);
  await writeFile(path.join(committedCacheDir, "manifest.json"), manifestText);
  await writeFile(path.join(committedCacheDir, "text.bin"), embeddingsBuffer);
  await writeFile(path.join(committedCacheDir, "visual.bin"), visualBuffer);

  const visualById = new Map(
    docs.map((doc) => [
      String(doc.id),
      {
        visual_caption: doc.visualCaption || "",
        visual_tags: doc.visualTags || [],
        visual_ocr: doc.visualOcr || "",
      },
    ]),
  );
  await buildAgentFiles({ bookmarks, visuals: visualById });

  const elapsed = ((Date.now() - started) / 1000).toFixed(2);
  console.log(`Wrote index for ${bookmarks.length} bookmarks`);
  console.log(`mediaOk=${mediaOk} mediaFail=${mediaFail} visualCount=${visualRows.length}`);
  console.log(`captionCount=${captionCount} multiFrameCount=${multiFrameCount} newlyCaptioned=${captioned} newlyMultiFrame=${multiFrame}`);
  console.log(`textHits=${textHits} visualHits=${visualHits} elapsedSec=${elapsed}`);
  console.log(`sourceSha256=${index.sourceSha256}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
