import "./app.css";
import { keepResult, scoreDocuments } from "./rank.js";
import { buildBm25, keywordReasons, splitConcepts } from "./tokenize.js";

const BASE = import.meta.env.BASE_URL;
const DIMS = 384;
const VISUAL_DIMS = 512;
const PAGE_SIZE = 40;
const THEME_KEY = "bookmark-search-theme";
const VIEW_KEY = "bookmark-search-view";
const blobUrls = [];
let mediaObserver = null;

const state = {
  bookmarks: [],
  docs: [],
  embeddings: null,
  visualEmbeddings: null,
  bm25: null,
  query: "",
  media: "all",
  lang: "all",
  topic: "all",
  textReady: false,
  visualReady: false,
  queryVector: null,
  visualQueryVector: null,
  conceptVectors: [],
  visualConceptVectors: [],
  worker: null,
  pending: new Map(),
  nextId: 1,
  visibleCount: PAGE_SIZE,
  ranked: [],
  view: "list",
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
  more: document.getElementById("load-more"),
  viewList: document.getElementById("view-list"),
  viewGrid: document.getElementById("view-grid"),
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

function applyView(view) {
  state.view = view === "grid" ? "grid" : "list";
  localStorage.setItem(VIEW_KEY, state.view);
  els.results.classList.toggle("grid", state.view === "grid");
  els.viewList.setAttribute("aria-pressed", state.view === "list" ? "true" : "false");
  els.viewGrid.setAttribute("aria-pressed", state.view === "grid" ? "true" : "false");
  for (const open of els.results.querySelectorAll(".open-x")) {
    open.textContent = state.view === "grid" ? "Open" : open.dataset.label || "Open on X";
  }
}

function initView() {
  applyView(localStorage.getItem(VIEW_KEY) === "grid" ? "grid" : "list");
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

async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to the textarea fallback.
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.left = "-9999px";
  document.body.append(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  area.remove();
  return ok;
}

function renderPosterFallback(bookmark, media) {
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
  return itemEl;
}

async function attachVideoSource(video) {
  if (video.dataset.ready === "1") return;
  if (video.dataset.loading === "1") {
    await new Promise((resolve, reject) => {
      video.addEventListener("loadeddata", resolve, { once: true });
      video.addEventListener("error", () => reject(new Error("video failed")), { once: true });
    });
    return;
  }
  video.dataset.loading = "1";
  const response = await fetch(video.dataset.src, { referrerPolicy: "no-referrer" });
  if (!response.ok) throw new Error(`video HTTP ${response.status}`);
  const blob = await response.blob();
  const objectUrl = URL.createObjectURL(blob);
  blobUrls.push(objectUrl);
  await new Promise((resolve, reject) => {
    video.addEventListener("loadeddata", resolve, { once: true });
    video.addEventListener("error", () => reject(new Error("video failed")), { once: true });
    video.src = objectUrl;
  });
  video.dataset.ready = "1";
}

function renderPlayableMedia(bookmark, media) {
  const itemEl = document.createElement("div");
  itemEl.className = "media-item playable";
  const video = document.createElement("video");
  video.poster = media.preview_image_url || "";
  video.muted = true;
  video.defaultMuted = true;
  video.playsInline = true;
  video.autoplay = true;
  video.loop = true;
  video.controls = media.type !== "animated_gif";
  video.setAttribute("muted", "");
  video.setAttribute("playsinline", "");
  video.setAttribute("autoplay", "");
  video.setAttribute("loop", "");
  video.setAttribute("referrerpolicy", "no-referrer");
  video.preload = "none";
  video.dataset.src = media.url;
  video.dataset.kind = media.type;
  video.setAttribute("aria-label", media.alt_text || (media.type === "animated_gif" ? "Animated GIF" : "Video"));

  const fallback = () => {
    itemEl.replaceWith(renderPosterFallback(bookmark, media));
  };
  video.addEventListener("error", () => {
    if (video.dataset.ready === "1") fallback();
  });

  itemEl.append(video);

  const badge = document.createElement("span");
  badge.className = "media-badge";
  badge.textContent = media.type === "animated_gif" ? "GIF" : "Video";
  itemEl.append(badge);
  return itemEl;
}

function videoIsVisible(video) {
  const rect = video.getBoundingClientRect();
  return rect.bottom > 0 && rect.top < window.innerHeight && rect.right > 0 && rect.left < window.innerWidth;
}

async function playVisibleVideo(video) {
  const itemEl = video.closest(".media-item");
  try {
    await attachVideoSource(video);
    if (!video.isConnected || !videoIsVisible(video)) return;
    await video.play().catch(() => {});
  } catch {
    if (!itemEl?.isConnected) return;
    const card = video.closest(".card");
    itemEl.replaceWith(
      renderPosterFallback(
        { url: card?.querySelector(".open-x")?.href || video.dataset.src },
        {
          type: video.dataset.kind,
          url: video.dataset.src,
          preview_image_url: video.getAttribute("poster"),
        },
      ),
    );
  }
}

function observePlayableMedia() {
  if (mediaObserver) mediaObserver.disconnect();
  mediaObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const video = entry.target;
        if (entry.isIntersecting) playVisibleVideo(video);
        else video.pause();
      }
    },
    { root: null, rootMargin: "48px 0px", threshold: 0.2 },
  );
  for (const video of els.results.querySelectorAll("video")) mediaObserver.observe(video);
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
  const scored = scoreDocuments({
    docs: state.docs,
    bookmarks: state.bookmarks,
    bm25: state.bm25,
    query,
    embeddings: state.embeddings,
    visualEmbeddings: state.visualEmbeddings,
    queryVector: state.queryVector,
    visualQueryVector: state.visualQueryVector,
    conceptVectors: state.conceptVectors,
    visualConceptVectors: state.visualConceptVectors,
    textReady: Boolean(state.textReady && state.queryVector),
    visualReady: Boolean(state.visualReady && state.visualQueryVector),
    dims: DIMS,
    visualDims: VISUAL_DIMS,
  });

  for (const item of scored) {
    if (!query) {
      item.reason = "";
      continue;
    }
    const text = Math.max(0, item.textScore);
    const visual = Math.max(0, item.visualScore);
    const reasons = keywordReasons(query, item.doc.searchText);
    if (item.conceptHits > 1) {
      item.reason = `Concepts ${item.conceptHits}/${splitConcepts(query).length}`;
      if (item.tagHits.length) item.reason += ` · ${item.tagHits.slice(0, 2).join(", ")}`;
    } else if (item.tagHits.length && visual >= 0.22) {
      item.reason = `Visual · ${item.tagHits.slice(0, 3).join(", ")}`;
    } else if (item.tagHits.length) {
      item.reason = `Visual tags · ${item.tagHits.slice(0, 3).join(", ")}`;
    } else if (state.visualReady && visual >= 0.24 && text >= 0.28) {
      item.reason = "Text + Visual";
    } else if (state.visualReady && visual >= 0.248 && item.ownExact === 0) {
      item.reason = `Visual ${Math.round(visual * 100)}%`;
    } else if (state.textReady && text > 0) {
      item.reason = reasons.length
        ? `Text ${Math.round(text * 100)}% · ${reasons.join(", ")}`
        : `Text ${Math.round(text * 100)}%`;
    } else if (reasons.length) {
      item.reason = `Keyword · ${reasons.join(", ")}`;
    } else if (item.doc.visualCaption && item.searchExact > 0) {
      item.reason = "Visual caption";
    } else {
      item.reason = item.keyword > 0 ? "Keyword match" : "";
    }
  }

  let ranked = scored.filter((item) => matchesFilters(item.doc));
  if (query) {
    ranked = ranked.filter((item) =>
      keepResult({
        keyword: item.keyword,
        ownExact: item.ownExact,
        searchExact: item.searchExact,
        tagHits: item.tagHits,
        textScore: item.textScore,
        visualScore: item.visualScore,
        hasVisual: item.hasVisual,
        textReady: Boolean(state.textReady && state.queryVector),
        visualReady: Boolean(state.visualReady && state.visualQueryVector),
        conceptHits: item.conceptHits,
      }),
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
      state.visibleCount = PAGE_SIZE;
      renderFilters();
      renderResults();
      window.scrollTo(0, 0);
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
  const { bookmark, reason, doc } = item;
  const card = document.createElement("article");
  card.className = "card";
  card.dataset.id = bookmark.id;
  card.dataset.author = bookmark.author?.username || "";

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
      if ((media.type === "video" || media.type === "animated_gif") && media.url) {
        grid.append(renderPlayableMedia(bookmark, media));
      } else {
        grid.append(renderPosterFallback(bookmark, media));
      }
    }
    card.append(grid);
  }

  if (doc.visualTags?.length) {
    const tags = document.createElement("div");
    tags.className = "visual-tags";
    for (const tag of doc.visualTags.slice(0, 6)) {
      const chip = document.createElement("span");
      chip.className = "visual-tag";
      chip.textContent = tag;
      tags.append(chip);
    }
    card.append(tags);
  }

  if (doc.visualCaption) {
    const caption = document.createElement("p");
    caption.className = "visual-caption";
    caption.textContent = doc.visualCaption.replace(/\s*Visible concepts:.*$/, "").slice(0, 140);
    if (caption.textContent) card.append(caption);
  }

  const actions = document.createElement("div");
  actions.className = "card-actions";
  const buttons = document.createElement("div");
  buttons.className = "card-buttons";
  const open = document.createElement("a");
  open.className = "open-x";
  open.href = bookmark.url;
  open.target = "_blank";
  open.rel = "noopener noreferrer";
  open.textContent = "Open on X";
  open.dataset.label = "Open on X";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "copy-link";
  copy.textContent = "Copy link";
  copy.setAttribute("aria-label", "Copy link to original post");
  copy.addEventListener("click", async () => {
    const ok = await copyText(bookmark.url);
    copy.textContent = ok ? "Copied!" : "Copy failed";
    copy.classList.toggle("copied", ok);
    window.setTimeout(() => {
      copy.textContent = "Copy link";
      copy.classList.remove("copied");
    }, 1400);
  });
  buttons.append(open, copy);
  const match = document.createElement("div");
  match.className = "match";
  match.textContent = reason || "";
  actions.append(buttons, match);
  card.append(actions);
  return card;
}

function renderResults() {
  state.ranked = rankDocuments();
  const visible = state.ranked.slice(0, state.visibleCount);
  for (const url of blobUrls) URL.revokeObjectURL(url);
  blobUrls.length = 0;
  els.results.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const item of visible) frag.append(renderCard(item));
  els.results.append(frag);
  observePlayableMedia();
  applyView(state.view);
  els.empty.hidden = state.ranked.length > 0;
  els.more.hidden = visible.length >= state.ranked.length;
  const total = state.bookmarks.length;
  if (!state.query.trim()) {
    els.count.textContent = `${Math.min(visible.length, state.ranked.length)} of ${state.ranked.length} bookmarks`;
  } else if (state.visualReady) {
    els.count.textContent = `${state.ranked.length} matches · text + visual`;
  } else if (state.textReady) {
    els.count.textContent = `${state.ranked.length} matches · visual ranking pending`;
  } else {
    els.count.textContent = `${state.ranked.length} keyword matches · semantic ranking pending`;
  }
  if (!state.query.trim() && state.ranked.length === total) {
    els.count.textContent = `${visible.length} of ${total} bookmarks`;
  }
}

function workerCall(type, text) {
  return new Promise((resolve, reject) => {
    const id = state.nextId++;
    state.pending.set(id, { resolve, reject });
    state.worker.postMessage({ id, type, text });
  });
}

async function updateQueryVectors() {
  const query = state.query.trim();
  if (!query) {
    state.queryVector = null;
    state.visualQueryVector = null;
    state.conceptVectors = [];
    state.visualConceptVectors = [];
    return;
  }
  const concepts = splitConcepts(query);
  if (state.textReady) {
    const result = await workerCall("embed-text", query);
    if (state.query.trim() !== query) return;
    state.queryVector = Float32Array.from(result.vector);
    const conceptVectors = [];
    if (concepts.length > 1) {
      for (const concept of concepts) {
        const embedded = await workerCall("embed-text", concept);
        if (state.query.trim() !== query) return;
        conceptVectors.push(Float32Array.from(embedded.vector));
      }
    }
    state.conceptVectors = conceptVectors;
  }
  if (state.visualReady) {
    const result = await workerCall("embed-visual", query);
    if (state.query.trim() !== query) return;
    state.visualQueryVector = Float32Array.from(result.vector);
    const visualConceptVectors = [];
    if (concepts.length > 1) {
      for (const concept of concepts) {
        const embedded = await workerCall("embed-visual", concept);
        if (state.query.trim() !== query) return;
        visualConceptVectors.push(Float32Array.from(embedded.vector));
      }
    }
    state.visualConceptVectors = visualConceptVectors;
  }
}

let searchTimer = 0;
async function onQueryChanged() {
  const value = els.input.value;
  state.query = value;
  state.visibleCount = PAGE_SIZE;
  els.clear.hidden = !value;
  renderResults();
  window.scrollTo(0, 0);
  window.clearTimeout(searchTimer);
  searchTimer = window.setTimeout(async () => {
    try {
      await updateQueryVectors();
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
  const [bookmarksRes, indexRes, embeddingsRes, visualRes] = await Promise.all([
    fetch(`${BASE}data/bookmarks.json`),
    fetch(`${BASE}data/search-index.json`),
    fetch(`${BASE}data/embeddings.bin`),
    fetch(`${BASE}data/visual-embeddings.bin`),
  ]);
  if (!bookmarksRes.ok || !indexRes.ok || !embeddingsRes.ok || !visualRes.ok) {
    throw new Error("Failed to load bookmark index");
  }
  const bookmarks = await bookmarksRes.json();
  const index = await indexRes.json();
  const embeddings = new Float32Array(await embeddingsRes.arrayBuffer());
  const visualEmbeddings = new Float32Array(await visualRes.arrayBuffer());
  if (bookmarks.length !== index.count || embeddings.length !== index.count * DIMS) {
    throw new Error("Index does not match bookmarks");
  }
  const byId = new Map(bookmarks.map((bookmark) => [bookmark.id, bookmark]));
  state.docs = index.docs;
  state.bookmarks = index.docs.map((doc) => byId.get(doc.id));
  state.embeddings = embeddings;
  state.visualEmbeddings = visualEmbeddings;
  state.bm25 = buildBm25(index.docs);
}

async function startModels() {
  state.worker = new Worker(new URL("./embed-worker.js", import.meta.url), { type: "module" });
  state.worker.onmessage = (event) => {
    const pending = state.pending.get(event.data.id);
    if (!pending) return;
    state.pending.delete(event.data.id);
    if (event.data.ok) pending.resolve(event.data);
    else pending.reject(new Error(event.data.error || "Worker error"));
  };
  try {
    setPill("pill-loading", "Loading semantics…");
    await workerCall("load-text");
    state.textReady = true;
    setPill("pill-loading", "Loading visual…");
    await updateQueryVectors();
    if (state.query.trim()) renderResults();
    await workerCall("load-visual");
    state.visualReady = true;
    setPill("pill-ready", "Search ready");
    await updateQueryVectors();
    if (state.query.trim()) renderResults();
  } catch (error) {
    if (state.textReady) setPill("pill-ready", "Text search ready");
    else setPill("pill-loading", "Keyword search only");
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
  initView();
  renderFilters();
  els.viewList.addEventListener("click", () => applyView("list"));
  els.viewGrid.addEventListener("click", () => applyView("grid"));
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
  els.more.addEventListener("click", () => {
    state.visibleCount += PAGE_SIZE;
    renderResults();
  });

  try {
    await loadIndex();
    renderResults();
  } catch (error) {
    els.count.textContent = "Could not load bookmarks.";
    throw error;
  }

  startModels();
  registerWorker();
}

main();
