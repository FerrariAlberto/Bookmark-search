import { createServer } from "node:http";
import { mkdir, readFile, stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, "dist");
const BASE = "/Bookmark-search/";
const PORT = 4179;

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/manifest+json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".bin": "application/octet-stream",
  ".wasm": "application/wasm",
};

function startServer() {
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url || "/", `http://127.0.0.1:${PORT}`);
      if (!url.pathname.startsWith(BASE)) {
        res.writeHead(302, { Location: BASE });
        res.end();
        return;
      }
      let rel = decodeURIComponent(url.pathname.slice(BASE.length));
      if (!rel || rel.endsWith("/")) rel += "index.html";
      const file = path.normalize(path.join(dist, rel));
      if (!file.startsWith(dist)) {
        res.writeHead(403);
        res.end();
        return;
      }
      const info = await stat(file);
      if (!info.isFile()) throw new Error("not a file");
      const body = await readFile(file);
      res.writeHead(200, { "Content-Type": MIME[path.extname(file)] || "application/octet-stream" });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end("Not found");
    }
  });
  return new Promise((resolve) => {
    server.listen(PORT, "127.0.0.1", () => resolve(server));
  });
}

async function main() {
  const server = await startServer();
  const browser = await chromium.launch({
    executablePath: "/usr/bin/google-chrome",
    args: ["--no-sandbox", "--disable-gpu", "--autoplay-policy=no-user-gesture-required"],
  });
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 1,
    isMobile: true,
    hasTouch: true,
    permissions: ["clipboard-read", "clipboard-write"],
    userAgent:
      "Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(`pageerror: ${error.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console: ${msg.text()}`);
  });
  page.on("requestfailed", (request) => {
    const url = request.url();
    if (url.startsWith(`http://127.0.0.1:${PORT}`)) {
      errors.push(`requestfailed: ${url} ${request.failure()?.errorText || ""}`);
    }
  });

  await page.goto(`http://127.0.0.1:${PORT}${BASE}`, { waitUntil: "domcontentloaded" });
  await page.waitForSelector(".card");
  const initialCount = await page.locator(".card").count();
  if (initialCount !== 40) throw new Error(`Expected 40 paginated cards, found ${initialCount}`);
  const loadMoreVisible = await page.locator("#load-more").isVisible();
  if (!loadMoreVisible) throw new Error("Load more should be visible for 1185 bookmarks");
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  const loadMoreHit = await page.evaluate(() => {
    const btn = document.getElementById("load-more");
    const rect = btn.getBoundingClientRect();
    const top = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
    return top === btn || btn.contains(top);
  });
  if (!loadMoreHit) throw new Error("Load more is covered by another element");
  await page.evaluate(() => document.getElementById("load-more").click());
  const afterMore = await page.locator(".card").count();
  if (afterMore !== 80) throw new Error(`Expected 80 cards after Load more, found ${afterMore}`);

  const copyButtons = await page.locator(".copy-link").count();
  if (copyButtons !== afterMore) throw new Error(`Expected a Copy link button on every card, found ${copyButtons}`);
  const firstCard = page.locator(".card").first();
  const firstUrl = await firstCard.locator(".open-x").getAttribute("href");
  await firstCard.locator(".copy-link").click();
  await page.waitForFunction(
    () => document.querySelector(".card .copy-link")?.textContent === "Copied!",
    null,
    { timeout: 3000 },
  );
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  if (copied !== firstUrl) throw new Error(`Copy link wrote ${copied}, expected ${firstUrl}`);

  if (await page.locator(".video-toggle, .gif-toggle").count()) {
    throw new Error("Play overlays should be gone so videos and GIFs can autoplay");
  }

  async function assertAutoplay(kind) {
    const handle = await page.evaluateHandle((mediaKind) => {
      const videos = [...document.querySelectorAll(`video[data-kind="${mediaKind}"]`)];
      return (
        videos.find((video) => {
          const rect = video.getBoundingClientRect();
          return rect.bottom > 80 && rect.top < window.innerHeight - 40;
        }) || videos[0] || null
      );
    }, kind);
    const video = handle.asElement();
    if (!video) throw new Error(`Expected a ${kind} card`);
    await video.scrollIntoViewIfNeeded();
    await page.waitForFunction(
      (el) =>
        el &&
        !el.paused &&
        el.currentTime > 0 &&
        el.readyState >= 2 &&
        el.muted &&
        el.playsInline &&
        el.loop &&
        String(el.currentSrc || "").includes("video.twimg.com"),
      video,
      { timeout: 30000 },
    );
    const state = await video.evaluate((el) => ({
      paused: el.paused,
      currentTime: el.currentTime,
      readyState: el.readyState,
      controls: el.controls,
      muted: el.muted,
      autoplay: el.autoplay,
      playsinline: el.hasAttribute("playsinline"),
      currentSrc: el.currentSrc,
    }));
    if (kind === "video" && !state.controls) throw new Error("Videos should keep native controls");
    if (kind === "animated_gif" && state.controls) throw new Error("GIFs should loop without native controls");
    if (state.paused || state.currentTime <= 0 || !String(state.currentSrc).includes("video.twimg.com")) {
      throw new Error(`${kind} did not autoplay from video.twimg.com: ${JSON.stringify(state)}`);
    }
    return video;
  }

  const listVideo = await assertAutoplay("video");
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForFunction(
    (el) => el && el.paused,
    listVideo,
    { timeout: 5000 },
  );
  await assertAutoplay("animated_gif");

  await mkdir("/opt/cursor/artifacts", { recursive: true });
  await firstCard.locator(".copy-link").scrollIntoViewIfNeeded();
  await page.screenshot({ path: "/opt/cursor/artifacts/mobile_copy_link.png" });
  await listVideo.scrollIntoViewIfNeeded();
  await page.screenshot({ path: "/opt/cursor/artifacts/mobile_inline_video.png" });

  await page.click("#view-grid");
  await page.waitForFunction(() => document.getElementById("results")?.classList.contains("grid"));
  const gridLayout = await page.evaluate(() => {
    const results = document.getElementById("results");
    const cards = [...document.querySelectorAll(".card")].slice(0, 4);
    const columns = getComputedStyle(results).gridTemplateColumns.split(" ").filter(Boolean).length;
    const overflow = document.documentElement.scrollWidth > window.innerWidth + 1;
    const tops = cards.map((card) => Math.round(card.getBoundingClientRect().top));
    const sameRow = tops[0] === tops[1] && tops[2] === tops[3] && tops[0] !== tops[2];
    const stored = localStorage.getItem("bookmark-search-view");
    return { columns, overflow, sameRow, stored, width: window.innerWidth };
  });
  if (gridLayout.columns !== 2 || gridLayout.overflow || !gridLayout.sameRow || gridLayout.stored !== "grid") {
    throw new Error(`Grid 2×2 layout failed: ${JSON.stringify(gridLayout)}`);
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  await assertAutoplay("video");
  await assertAutoplay("animated_gif");
  await page.screenshot({ path: "/opt/cursor/artifacts/mobile_grid_2x2.png" });
  await page.click("#view-list");
  await page.waitForFunction(() => !document.getElementById("results")?.classList.contains("grid"));

  await page.fill("#search-input", "fire");
  await page.waitForTimeout(250);
  const keywordCount = await page.locator(".card").count();
  if (keywordCount < 1) throw new Error("Keyword search for fire returned no cards");

  await page.waitForFunction(
    () => document.getElementById("model-pill")?.textContent?.includes("Search ready"),
    null,
    { timeout: 240000 },
  );
  await page.waitForTimeout(800);

  const fireCards = await page.evaluate(() =>
    [...document.querySelectorAll(".card")].slice(0, 25).map((card) => ({
      id: card.dataset.id,
      author: card.dataset.author,
      text: card.querySelector(".post-text")?.textContent || "",
      tags: [...card.querySelectorAll(".visual-tag")].map((tag) => tag.textContent),
      reason: card.querySelector(".match")?.textContent || "",
    })),
  );
  const fireLead = fireCards.slice(0, 5);
  const fireLeadOk = fireLead.every(
    (card) =>
      /\b(fire|flame|flames|ember|burn|burning|fireball|explosion|lava|torch)\b|🔥/i.test(card.text) ||
      card.tags.some((tag) => /fire|flame|ember|explosion|lava|torch|burn/.test(tag)),
  );
  if (!fireLeadOk) {
    console.log(fireLead);
    throw new Error("Expected fire search to rank fire, flame, and explosion posts at the top");
  }
  const authors = new Set(fireCards.map((card) => card.author));
  const needed = ["XorDev", "DoubleGum_", "VFX_Therapy", "TheMirzaBeig", "jettelly", "PochekuninaYana"];
  const missing = needed.filter((author) => !authors.has(author));
  if (missing.length) {
    console.log(fireCards);
    throw new Error(`Fire search top cards missing authors: ${missing.join(", ")}`);
  }
  const visualOnly = fireCards.find(
    (card) =>
      !/\b(fire|flame|flames|ember|burn|fireball)\b|🔥/i.test(card.text) &&
      (card.tags.some((tag) => /fire|flame|ember|explosion/.test(tag)) || /Visual/i.test(card.reason)),
  );
  if (!visualOnly) {
    console.log(fireCards);
    throw new Error("Expected a visually matched fire card whose text does not mention fire");
  }

  await mkdir("/opt/cursor/artifacts", { recursive: true });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: "/opt/cursor/artifacts/mobile_fire_search.png" });
  const topAuthorsVisible = await page.evaluate(() =>
    [...document.querySelectorAll(".card")].slice(0, 3).map((card) => card.dataset.author),
  );
  if (!topAuthorsVisible.length) throw new Error("Fire search screenshot has no visible cards");

  await page.fill("#search-input", "anime body deformation, rigging, topology");
  await page.waitForTimeout(1200);
  await page.waitForFunction(
    () => document.querySelectorAll(".card").length > 0,
    null,
    { timeout: 30000 },
  );
  const techCards = await page.evaluate(() =>
    [...document.querySelectorAll(".card")].slice(0, 10).map((card) => ({
      id: card.dataset.id,
      author: card.dataset.author,
      text: card.querySelector(".post-text")?.textContent || "",
      tags: [...card.querySelectorAll(".visual-tag")].map((tag) => tag.textContent),
      caption: card.querySelector(".visual-caption")?.textContent || "",
      reason: card.querySelector(".match")?.textContent || "",
    })),
  );
  const techAuthors = new Set(techCards.map((card) => card.author));
  const neededTech = ["Koi_Models", "jettelly", "theCGchannel", "louisdumont", "RotemNinyo", "80Level"];
  const missingTech = neededTech.filter((author) => !techAuthors.has(author));
  if (missingTech.length) {
    console.log(techCards);
    throw new Error(`Technical search top cards missing authors: ${missingTech.join(", ")}`);
  }
  await page.evaluate(() => {
    window.scrollTo(0, 0);
    const input = document.getElementById("search-input");
    if (input) input.scrollLeft = 0;
  });
  await page.screenshot({ path: "/opt/cursor/artifacts/mobile_anime_rigging_topology_search.png" });

  if (errors.length) {
    throw new Error(`Browser console errors:\n${errors.join("\n")}`);
  }

  console.log("Browser verification passed at 390x844");
  console.log(`initial=${initialCount} afterMore=${afterMore} fireCards=${keywordCount}`);
  await browser.close();
  server.close();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
