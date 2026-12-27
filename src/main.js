import "./app.css";
import { bm25Score, buildBm25, keywordReasons, tokenize } from "./tokenize.js";

const BASE = import.meta.env.BASE_URL;
const DIMS = 384;
const THEME_KEY = "bookmark-search-theme";

const state = {
  bookmarks: [],
  docs: [],
  embeddings: null,
  bm25: null,
  query: "",
  media: "all",
  lang: "all",
  topic: "all",
  semanticReady: false,
  semanticError: "",
  queryVector: null,
  worker: null,
  pending: new Map(),
  nextId: 1,
};

const els = {
  input: document.getElementById("search-input"),
  clear: document.getElementById("search-clear"),
  filters: document.getElementById("filters"),
  results: document.getElementById("results"),
  count: document.getElementById("results-count"),
  empty: document.getElementById("empty-state"),
  pill: document.getElementById("model-pill"),
  theme: document.getElementById("theme-toggle"),
  form: document.getElementById("search-form"),
};

const FILTERS = [
  { group: "media", id: "all", label: "All" },
  { group: "media", id: "video", label: "Video" },
  { group: "media", id: "photo", label: "Photo" },
  { group: "media", id: "links", label: "Links" },
  { group: "lang", id: "en", label: "EN" },
  { group: "lang", id: "it", label: "IT" },
  { group: "lang", id: "ja", label: "JA" },
  { group: "lang", id: "zh", label: "ZH" },
  { group: "lang", id: "ko", label: "KO" },
  { group: "topic", id: "ai", label: "AI" },
  { group: "topic", id: "3d", label: "3D" },
  { group: "topic", id: "gamedev", label: "Game Dev" },
  { group: "topic", id: "animation", label: "Animation" },
  { group: "topic", id: "rendering", label: "Rendering" },
];

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem(THEME_KEY, theme);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "light" ? "#ffffff" : "#000000");
}

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  applyTheme(saved === "light" ? "light" : "dark");
}

function formatDate(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    year: date.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
  }).format(date);
}

function hostname(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

function avatarUrl(url) {
  if (!url) return "";
  return url.replace("_normal.", "_bigger.");
}

function mediaPreview(item) {
  if (item.type === "photo") return item.url;
  return item.preview_image_url || item.url;
}

function cosine(query, matrix, row) {
  let dot = 0;
  const offset = row * DIMS;
  for (let i = 0; i < DIMS; i += 1) dot += query[i] * matrix[offset + i];
  return dot;
}

function matchesFilters(doc) {
  if (state.media === "video" && !doc.hasVideo) return false;
  if (state.media === "photo" && !doc.hasPhoto) return false;
  if (state.media === "links" && !doc.hasLinks) return false;
  if (state.lang !== "all" && doc.lang !== state.lang) return false;
  if (state.topic !== "all" && !(doc.topics || []).includes(state.topic)) return false;
  return true;
}

function rankDocuments() {
  const query = state.query.trim();
  const queryTokens = tokenize(query);
  const scored = state.docs.map((doc, row) => {
    const bookmark = state.bookmarks[row];
    const keyword = query ? bm25Score(queryTokens, state.bm25.tokenized[row], state.bm25) : 0;
    const semantic = state.semanticReady && state.queryVector ? cosine(state.queryVector, state.embeddings, row) : 0;
    return { doc, bookmark, row, keyword, semantic };
  });

  const maxKeyword = Math.max(0, ...scored.map((item) => item.keyword));
  for (const item of scored) {
    const kw = maxKeyword > 0 ? item.keyword / maxKeyword : 0;
    if (!query) {
      item.score = 0;
      item.reason = "";
    } else if (state.semanticReady && state.queryVector) {
      item.score = Math.max(0, item.semantic) + 0.03 * kw;
      const reasons = keywordReasons(query, item.doc.searchText);
      item.reason = reasons.length
        ? `Semantic ${Math.round(Math.max(0, item.semantic) * 100)}% · ${reasons.join(", ")}`
        : `Semantic ${Math.round(Math.max(0, item.semantic) * 100)}%`;
    } else {
      item.score = kw;
      const reasons = keywordReasons(query, item.doc.searchText);
      item.reason = reasons.length ? `Keyword · ${reasons.join(", ")}` : kw > 0 ? "Keyword match" : "";
    }
  }

  let ranked = scored.filter((item) => matchesFilters(item.doc));
  if (query) {
    ranked = ranked.filter((item) =>
      state.semanticReady && state.queryVector
        ? item.semantic >= 0.3 || item.keyword > 0
        : item.keyword > 0,
    );
    ranked.sort((a, b) => b.score - a.score || new Date(b.bookmark.created_at) - new Date(a.bookmark.created_at));
  } else {
    ranked.sort((a, b) => new Date(b.bookmark.created_at) - new Date(a.bookmark.created_at));
  }
  return ranked;
}

function renderFilters() {
  els.filters.innerHTML = "";
  for (const filter of FILTERS) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = filter.label;
    const active =
      (filter.group === "media" && state.media === filter.id) ||
      (filter.group === "lang" && state.lang === filter.id) ||
      (filter.group === "topic" && state.topic === filter.id) ||
      (filter.group === "media" && filter.id === "all" && state.media === "all" && state.lang === "all" && state.topic === "all");
    const pressed =
      filter.group === "media"
        ? state.media === filter.id
        : filter.group === "lang"
          ? state.lang === filter.id
          : state.topic === filter.id;
    button.setAttribute("aria-pressed", String(filter.id === "all" ? active : pressed));
    button.addEventListener("click", () => {
      if (filter.group === "media") state.media = filter.id;
      if (filter.group === "lang") state.lang = state.lang === filter.id ? "all" : filter.id;
      if (filter.group === "topic") state.topic = state.topic === filter.id ? "all" : filter.id;
      if (filter.id === "all") {
        state.media = "all";
        state.lang = "all";
        state.topic = "all";
      }
      renderFilters();
      renderResults();
    });
    els.filters.append(button);
  }
}

function textBlock(text) {
  const wrap = document.createElement("div");
  const p = document.createElement("p");
  p.className = "post-text";
  p.textContent = text || "";
  wrap.append(p);
  if ((text || "").length > 280) {
    p.classList.add("clamp");
    const more = document.createElement("button");
    more.type = "button";
    more.className = "expand-btn";
    more.textContent = "Show more";
    more.addEventListener("click", () => {
      const clamped = p.classList.toggle("clamp");
      more.textContent = clamped ? "Show more" : "Show less";
    });
    wrap.append(more);
  }
  return wrap;
}

function renderCard(item) {
  const { bookmark, reason } = item;
  const card = document.createElement("article");
  card.className = "card";
  card.dataset.id = bookmark.id;

  const head = document.createElement("div");
  head.className = "card-head";
  const avatar = document.createElement("img");
  avatar.className = "avatar";
  avatar.alt = "";
  avatar.loading = "lazy";
  avatar.src = avatarUrl(bookmark.author?.profile_image_url);
  avatar.addEventListener("error", () => {
    avatar.removeAttribute("src");
  });
  const who = document.createElement("div");
  who.className = "who";
  const line = document.createElement("div");
  line.className = "who-line";
  const name = document.createElement("span");
  name.className = "display-name";
  name.textContent = bookmark.author?.name || "Unknown";
  const handle = document.createElement("span");
  handle.className = "handle";
  handle.textContent = `@${bookmark.author?.username || "unknown"}`;
  const date = document.createElement("time");
  date.className = "date";
  date.dateTime = bookmark.created_at;
  date.textContent = formatDate(bookmark.created_at);
  line.append(name, handle, date);
  who.append(line);
  head.append(avatar, who);
  card.append(head);
  card.append(textBlock(bookmark.text));

  if (bookmark.quoted_post?.text) {
    const quote = document.createElement("blockquote");
    quote.className = "quote";
    const author = document.createElement("div");
    author.className = "quote-author";
    const qName = bookmark.quoted_post.author_name || bookmark.quoted_post.author_username || "Quoted post";
    author.textContent = bookmark.quoted_post.author_username
      ? `${qName} · @${bookmark.quoted_post.author_username}`
      : qName;
    const qt = document.createElement("p");
    qt.textContent = bookmark.quoted_post.text;
    quote.append(author, qt);
    card.append(quote);
  }

  if (bookmark.links?.length) {
    for (const link of bookmark.links) {
      const box = document.createElement("div");
      box.className = "link-card";
      const anchor = document.createElement("a");
      anchor.href = link.url;
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer";
      const host = document.createElement("div");
      host.className = "link-host";
      host.textContent = hostname(link.url);
      const title = document.createElement("div");
      title.className = "link-title";
      title.textContent = link.title || link.url;
      anchor.append(host, title);
      if (link.description) {
        const desc = document.createElement("p");
        desc.textContent = link.description;
        anchor.append(desc);
      }
      box.append(anchor);
      card.append(box);
    }
  }

  if (bookmark.media?.length) {
    const grid = document.createElement("div");
    grid.className = `media-grid${bookmark.media.length === 1 ? " single" : ""}`;
    for (const media of bookmark.media.slice(0, 4)) {
      const itemEl = document.createElement("a");
      itemEl.className = "media-item";
      itemEl.href = bookmark.url;
      itemEl.target = "_blank";
      itemEl.rel = "noopener noreferrer";
      const img = document.createElement("img");
      img.loading = "lazy";
      img.alt = media.alt_text || "";
      img.src = mediaPreview(media);
      img.addEventListener("error", () => {
        itemEl.remove();
      });
      itemEl.append(img);
      if (media.type === "video" || media.type === "animated_gif") {
        const badge = document.createElement("span");
        badge.className = "media-badge";
        badge.textContent = media.type === "animated_gif" ? "GIF" : "Video";
        itemEl.append(badge);
      }
      grid.append(itemEl);
    }
    card.append(grid);
  }

  const actions = document.createElement("div");
  actions.className = "card-actions";
  const open = document.createElement("a");
  open.className = "open-x";
  open.href = bookmark.url;
  open.target = "_blank";
  open.rel = "noopener noreferrer";
  open.textContent = "Open on X";
  const match = document.createElement("div");
  match.className = "match";
  match.textContent = reason || "";
  actions.append(open, match);
  card.append(actions);
  return card;
}

function renderResults() {
  const ranked = rankDocuments();
  els.results.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const item of ranked) frag.append(renderCard(item));
  els.results.append(frag);
  els.empty.hidden = ranked.length > 0;
  const total = state.bookmarks.length;
  if (!state.query.trim()) {
    els.count.textContent = `${ranked.length} of ${total} bookmarks`;
  } else if (state.semanticReady) {
    els.count.textContent = `${ranked.length} semantic matches`;
  } else {
    els.count.textContent = `${ranked.length} keyword matches · semantic ranking pending`;
  }
}

function workerCall(type, text) {
  return new Promise((resolve, reject) => {
    const id = state.nextId++;
    state.pending.set(id, { resolve, reject });
    state.worker.postMessage({ id, type, text });
  });
}

async function updateQueryVector() {
  const query = state.query.trim();
  if (!query || !state.semanticReady) {
    state.queryVector = null;
    return;
  }
  const result = await workerCall("embed", query);
  if (state.query.trim() !== query) return;
  state.queryVector = Float32Array.from(result.vector);
}

let searchTimer = 0;
async function onQueryChanged() {
  const value = els.input.value;
  state.query = value;
  els.clear.hidden = !value;
  renderResults();
  window.clearTimeout(searchTimer);
  searchTimer = window.setTimeout(async () => {
    try {
      await updateQueryVector();
      renderResults();
    } catch (error) {
      console.warn(error);
    }
  }, 90);
}

function setPill(kind, text) {
  els.pill.className = `pill ${kind}`;
  els.pill.textContent = text;
}

async function loadIndex() {
  const [bookmarksRes, indexRes, embeddingsRes] = await Promise.all([
    fetch(`${BASE}data/bookmarks.json`),
    fetch(`${BASE}data/search-index.json`),
    fetch(`${BASE}data/embeddings.bin`),
  ]);
  if (!bookmarksRes.ok || !indexRes.ok || !embeddingsRes.ok) {
    throw new Error("Failed to load bookmark index");
  }
  const bookmarks = await bookmarksRes.json();
  const index = await indexRes.json();
  const buffer = await embeddingsRes.arrayBuffer();
  const embeddings = new Float32Array(buffer);
  if (bookmarks.length !== index.count || embeddings.length !== index.count * DIMS) {
    throw new Error("Index does not match bookmarks");
  }
  const byId = new Map(bookmarks.map((bookmark) => [bookmark.id, bookmark]));
  state.docs = index.docs;
  state.bookmarks = index.docs.map((doc) => byId.get(doc.id));
  state.embeddings = embeddings;
  state.bm25 = buildBm25(index.docs);
}

async function startSemanticModel() {
  state.worker = new Worker(new URL("./embed-worker.js", import.meta.url), { type: "module" });
  state.worker.onmessage = (event) => {
    const pending = state.pending.get(event.data.id);
    if (!pending) return;
    state.pending.delete(event.data.id);
    if (event.data.ok) pending.resolve(event.data);
    else pending.reject(new Error(event.data.error || "Worker error"));
  };
  try {
    await workerCall("load");
    state.semanticReady = true;
    setPill("pill-ready", "Semantic ready");
    await updateQueryVector();
    renderResults();
  } catch (error) {
    state.semanticError = error.message;
    setPill("pill-loading", "Keyword search only");
  }
}

function registerWorker() {
  if (!("serviceWorker" in navigator)) return;
  window.addEventListener("load", () => {
    navigator.serviceWorker.register(`${BASE}sw.js`, { scope: BASE }).catch(() => {});
  });
}

async function main() {
  initTheme();
  renderFilters();
  els.theme.addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light");
  });
  els.form.addEventListener("submit", (event) => event.preventDefault());
  els.input.addEventListener("input", onQueryChanged);
  els.clear.addEventListener("click", () => {
    els.input.value = "";
    onQueryChanged();
    els.input.focus();
  });

  try {
    await loadIndex();
    renderResults();
  } catch (error) {
    els.count.textContent = "Could not load bookmarks.";
    throw error;
  }

  startSemanticModel();
  registerWorker();
}

main();
