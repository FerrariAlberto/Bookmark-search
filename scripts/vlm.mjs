import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AutoProcessor,
  Florence2ForConditionalGeneration,
  RawImage,
  env,
} from "@huggingface/transformers";
import { VLM_DTYPE, VLM_MODEL_ID } from "./shared.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
env.cacheDir = path.join(root, ".cache", "huggingface");
env.allowLocalModels = false;

let loaded = null;

export async function loadVlm() {
  if (!loaded) {
    const model = await Florence2ForConditionalGeneration.from_pretrained(VLM_MODEL_ID, { dtype: VLM_DTYPE });
    const processor = await AutoProcessor.from_pretrained(VLM_MODEL_ID);
    loaded = { model, processor };
  }
  return loaded;
}

async function runTask(imageBytes, task, maxNewTokens) {
  const { model, processor } = await loadVlm();
  const image = await RawImage.fromBlob(new Blob([imageBytes]));
  const inputs = await processor(image, task);
  const ids = await model.generate({ ...inputs, max_new_tokens: maxNewTokens });
  const text = processor.batch_decode(ids, { skip_special_tokens: false })[0];
  const result = processor.post_process_generation(text, task, image.size);
  return result[task];
}

function cleanCaption(value) {
  return String(value || "")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function conciseCaption(value) {
  const clean = cleanCaption(value);
  if (!clean) return "";
  return clean
    .split(/(?<=[.!?])\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .join(" ")
    .slice(0, 220);
}

function looksLikeReadableOcr(text) {
  const words = text.toLowerCase().match(/[a-z]{3,}/g) || [];
  const spaces = (text.match(/\s/g) || []).length;
  if (words.length < 4 || spaces < 3) return false;
  if (words.some((word) => word.length > 18)) return false;
  const long = words.filter((word) => word.length > 12).length;
  if (long / words.length > 0.2) return false;
  const avg = words.reduce((sum, word) => sum + word.length, 0) / words.length;
  if (avg > 8.5) return false;
  const vowels = words.filter((word) => /[aeiou]/.test(word)).length;
  return vowels / words.length > 0.6;
}

function cleanOcr(value) {
  const labels = Array.isArray(value?.labels) ? value.labels : [value];
  const text = labels
    .map((item) => String(item || "").replace(/\s+/g, " ").trim())
    .filter((item) => item && item.length > 1 && !/^[\d\W]+$/.test(item))
    .join(" ");
  if (!looksLikeReadableOcr(text)) return "";
  return text.slice(0, 400);
}

export async function captionImage(imageBytes) {
  try {
    return cleanCaption(await runTask(imageBytes, "<MORE_DETAILED_CAPTION>", 160));
  } catch {
    return "";
  }
}

export async function ocrImage(imageBytes) {
  try {
    return cleanOcr(await runTask(imageBytes, "<OCR>", 120));
  } catch {
    return "";
  }
}

export function synthesizeCaption(frameCaptions, visualTags) {
  const unique = [];
  for (const caption of frameCaptions) {
    const clean = conciseCaption(caption);
    if (clean && !unique.includes(clean)) unique.push(clean);
  }
  const tagLine = visualTags?.length ? ` Visible concepts: ${visualTags.join(", ")}.` : "";
  return `${unique.join(" ")}${tagLine}`.trim().slice(0, 700);
}

export function mergeOcr(parts) {
  const unique = [];
  for (const part of parts) {
    const clean = typeof part === "string" && looksLikeReadableOcr(part) ? part.replace(/\s+/g, " ").trim() : cleanOcr(part);
    if (clean && looksLikeReadableOcr(clean) && !unique.includes(clean)) unique.push(clean);
  }
  return unique.join(" ").slice(0, 500);
}
