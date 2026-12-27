import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { sampleBookmarkMedia } from "./media-sample.mjs";
import { captionImage, loadVlm, mergeOcr, ocrImage, synthesizeCaption } from "./vlm.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ids = [
  "2085028399374795029",
  "2075203324823932936",
  "2076552870065774785",
  "2051050070439502175",
  "2050289400618045921",
];

const bookmarks = JSON.parse(await readFile(path.join(root, "data", "bookmarks.json"), "utf8"));
await loadVlm();
for (const id of ids) {
  const bookmark = bookmarks.find((item) => item.id === id);
  const started = Date.now();
  const frames = await sampleBookmarkMedia(bookmark);
  const captions = [];
  const ocrs = [];
  for (const frame of frames) {
    captions.push(await captionImage(frame.bytes));
    ocrs.push(await ocrImage(frame.bytes));
  }
  console.log(`\n@${bookmark.author.username} ${id} frames=${frames.length} sources=${frames.map((f) => f.source).join(",")} ${(Date.now() - started) / 1000}s`);
  console.log("caption:", synthesizeCaption(captions, []));
  console.log("ocr:", mergeOcr(ocrs));
}
