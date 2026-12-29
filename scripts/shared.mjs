export const MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const MODEL_DTYPE = "q8";
export const EMBEDDING_DIMS = 384;
export const INDEX_VERSION = 3;
export const VISUAL_MODEL_ID = "Xenova/clip-vit-base-patch32";
export const VISUAL_DIMS = 512;
export const VLM_MODEL_ID = "onnx-community/Florence-2-base-ft";
export const VLM_DTYPE = "fp32";
export const PAGE_SIZE = 40;
export const FRAME_PCTS = [0.15, 0.5, 0.85];

const HASHTAG_RE = /#([\p{L}\p{N}_]+)/gu;

export function detectLanguage(text) {
  const value = text || "";
  if (/[\u3040-\u30ff]/.test(value)) return "ja";
  if (/[\uac00-\ud7af]/.test(value)) return "ko";
  if (/[\u4e00-\u9fff]/.test(value)) return "zh";
  if (/[àèéìòùÀÈÉÌÒÙ]/.test(value) || /\b(il|lo|la|gli|che|per|sono|nella|questo|questa)\b/i.test(value)) {
    return "it";
  }
  if (/[áéíóúñ¿¡]/i.test(value)) return "es";
  if (/[äöüß]/i.test(value)) return "de";
  if (/[àâçéèêëîïôùûüÿœæ]/i.test(value)) return "fr";
  return "en";
}

export function bookmarkSearchText(bookmark) {
  const parts = [];
  if (bookmark.text) parts.push(bookmark.text);
  if (bookmark.quoted_post?.text) parts.push(bookmark.quoted_post.text);
  if (bookmark.quoted_post?.author_name) parts.push(bookmark.quoted_post.author_name);
  if (bookmark.quoted_post?.author_username) parts.push(bookmark.quoted_post.author_username);
  if (bookmark.author?.name) parts.push(bookmark.author.name);
  if (bookmark.author?.username) parts.push(bookmark.author.username);
  for (const link of bookmark.links || []) {
    if (link.title) parts.push(link.title);
    if (link.description) parts.push(link.description);
    if (link.url) parts.push(link.url);
  }
  const tags = new Set(bookmark.hashtags || []);
  const tagSource = `${bookmark.text || ""} ${bookmark.quoted_post?.text || ""}`;
  for (const match of tagSource.matchAll(HASHTAG_RE)) tags.add(match[1]);
  if (tags.size) parts.push([...tags].join(" "));
  for (const media of bookmark.media || []) {
    if (media.alt_text) parts.push(media.alt_text);
  }
  if (bookmark.visual_tags?.length) parts.push(bookmark.visual_tags.join(" "));
  if (bookmark.visual_caption) parts.push(bookmark.visual_caption);
  if (bookmark.visual_ocr) parts.push(bookmark.visual_ocr);
  return parts.join("\n").replace(/\s+/g, " ").trim();
}

export function mediaSampleKey(bookmark) {
  return (bookmark.media || [])
    .map((media) => [media.type || "", media.url || "", media.preview_image_url || ""].join("|"))
    .join(";");
}

export function mediaPreviewUrl(bookmark) {
  for (const media of bookmark.media || []) {
    if (media.type === "photo" && media.url) return media.url;
  }
  for (const media of bookmark.media || []) {
    if (media.preview_image_url) return media.preview_image_url;
    if (media.url && media.type !== "video") return media.url;
  }
  return "";
}

export function contentHash(text) {
  return text;
}

export function mediaFlags(bookmark) {
  const types = new Set((bookmark.media || []).map((item) => item.type));
  return {
    hasVideo: types.has("video") || types.has("animated_gif"),
    hasPhoto: types.has("photo"),
    hasLinks: Array.isArray(bookmark.links) && bookmark.links.length > 0,
  };
}

const TOPIC_RULES = [
  { id: "ai", label: "AI", pattern: /\b(ai|claude|opus|gpt|chatgpt|llm|agent|codex|nano banana|astra)\b|人工知能|生成/i },
  { id: "3d", label: "3D", pattern: /\b(3d|blender|unity|mesh(?:es)?|fbx|gltf|vrm|avatars?)\b|３Ｄ|モデル/i },
  { id: "gamedev", label: "Game Dev", pattern: /\b(gamedev|indiedev|indiegame|godot|unity3d|unreal|game maker|steam)\b|#gamedev|#indiedev|ゲーム/i },
  { id: "animation", label: "Animation", pattern: /(?:\b|(?<=\d)|#)animat(?:e|es|ed|ing|ion|ions|or|ors)?\b|\b(spine|rig(?:s|ged|ging)?|ik|motions?|vfx|shaders?)\b|アニメ|表情/i },
  { id: "rendering", label: "Rendering", pattern: /\b(shaders?|render(?:s|ed|ing|er|ers)?|gi|global illumination|luts?|textures?|gpu|occlusion)\b|レンダ/i },
];

export function detectTopics(searchText) {
  return TOPIC_RULES.filter((rule) => rule.pattern.test(searchText)).map((rule) => rule.id);
}

export const TOPIC_FILTERS = TOPIC_RULES.map(({ id, label }) => ({ id, label }));

export function l2Normalize(vector) {
  let sum = 0;
  for (let i = 0; i < vector.length; i += 1) sum += vector[i] * vector[i];
  const norm = Math.sqrt(sum) || 1;
  const out = new Float32Array(vector.length);
  for (let i = 0; i < vector.length; i += 1) out[i] = vector[i] / norm;
  return out;
}

export function meanPool(vectors) {
  const dims = vectors[0].length;
  const acc = new Float32Array(dims);
  for (const vector of vectors) {
    for (let i = 0; i < dims; i += 1) acc[i] += vector[i];
  }
  for (let i = 0; i < dims; i += 1) acc[i] /= vectors.length;
  return l2Normalize(acc);
}

export function chunkText(text, maxChars = 240, overlap = 50) {
  const clean = (text || "").trim();
  if (!clean) return [""];
  if (clean.length <= maxChars) return [clean];
  const chunks = [];
  let start = 0;
  while (start < clean.length) {
    let end = Math.min(clean.length, start + maxChars);
    if (end < clean.length) {
      const slice = clean.slice(start, end);
      const breakAt = Math.max(slice.lastIndexOf("。"), slice.lastIndexOf(". "), slice.lastIndexOf(" "), slice.lastIndexOf("\n"));
      if (breakAt > maxChars * 0.5) end = start + breakAt + 1;
    }
    chunks.push(clean.slice(start, end).trim());
    if (end >= clean.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks.filter(Boolean);
}
