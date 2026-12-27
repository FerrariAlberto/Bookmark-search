import {
  AutoTokenizer,
  CLIPTextModelWithProjection,
  env,
  pipeline,
} from "@huggingface/transformers";

const TEXT_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
const VISUAL_MODEL_ID = "Xenova/clip-vit-base-patch32";

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

let textPromise = null;
let visualPromise = null;

function sameVector(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function l2Normalize(vector) {
  let sum = 0;
  for (let i = 0; i < vector.length; i += 1) sum += vector[i] * vector[i];
  const norm = Math.sqrt(sum) || 1;
  return Array.from(vector, (value) => value / norm);
}

async function embedTextStable(extractor, text) {
  let previous = Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const current = Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);
    if (sameVector(previous, current)) return current;
    previous = current;
  }
  return previous;
}

function getTextExtractor() {
  if (!textPromise) {
    textPromise = pipeline("feature-extraction", TEXT_MODEL_ID, { dtype: "q8" });
  }
  return textPromise;
}

async function getVisualEncoder() {
  if (!visualPromise) {
    visualPromise = Promise.all([
      AutoTokenizer.from_pretrained(VISUAL_MODEL_ID),
      CLIPTextModelWithProjection.from_pretrained(VISUAL_MODEL_ID, { dtype: "q8" }),
    ]);
  }
  return visualPromise;
}

self.onmessage = async (event) => {
  const { id, type, text } = event.data || {};
  try {
    if (type === "load-text") {
      await getTextExtractor();
      self.postMessage({ id, ok: true, type: "text-ready" });
      return;
    }
    if (type === "load-visual") {
      await getVisualEncoder();
      self.postMessage({ id, ok: true, type: "visual-ready" });
      return;
    }
    if (type === "embed-text") {
      const extractor = await getTextExtractor();
      const vector = await embedTextStable(extractor, text || "");
      self.postMessage({ id, ok: true, type: "text-embedding", vector });
      return;
    }
    if (type === "embed-visual") {
      const [tokenizer, model] = await getVisualEncoder();
      const inputs = tokenizer(text || "", { padding: true, truncation: true });
      const { text_embeds } = await model(inputs);
      self.postMessage({
        id,
        ok: true,
        type: "visual-embedding",
        vector: l2Normalize(Array.from(text_embeds.data)),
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
