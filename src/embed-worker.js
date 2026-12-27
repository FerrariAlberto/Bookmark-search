import { env, pipeline } from "@huggingface/transformers";

const MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

let extractorPromise = null;

function sameVector(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

async function embedStable(extractor, text) {
  let previous = Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const current = Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);
    if (sameVector(previous, current)) return current;
    previous = current;
  }
  return previous;
}

function getExtractor() {
  if (!extractorPromise) {
    extractorPromise = pipeline("feature-extraction", MODEL_ID, {
      dtype: "q8",
    });
  }
  return extractorPromise;
}

self.onmessage = async (event) => {
  const { id, type, text } = event.data || {};
  try {
    if (type === "load") {
      await getExtractor();
      self.postMessage({ id, ok: true, type: "ready" });
      return;
    }
    if (type === "embed") {
      const extractor = await getExtractor();
      const vector = await embedStable(extractor, text || "");
      self.postMessage({
        id,
        ok: true,
        type: "embedding",
        vector,
      });
    }
  } catch (error) {
    self.postMessage({
      id,
      ok: false,
      error: error?.message || String(error),
    });
  }
};
