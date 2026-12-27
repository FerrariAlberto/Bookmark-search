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
    args: ["--no-sandbox", "--disable-gpu"],
  });
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 1,
    isMobile: true,
    hasTouch: true,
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

  await page.goto(`http://127.0.0.1:${PORT}${BASE}`, { waitUntil: "networkidle" });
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
    [...document.querySelectorAll(".card")].slice(0, 12).map((card) => ({
      id: card.dataset.id,
      author: card.dataset.author,
      text: card.querySelector(".post-text")?.textContent || "",
      tags: [...card.querySelectorAll(".visual-tag")].map((tag) => tag.textContent),
      reason: card.querySelector(".match")?.textContent || "",
    })),
  );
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
  await page.evaluate(() => window.scrollTo(0, 0));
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
