import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { FRAME_PCTS } from "./shared.mjs";

function run(command, args, timeoutMs) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: ["ignore", "pipe", "pipe"] });
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`${command} timed out`));
    }, timeoutMs);
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });
    child.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(stderr.trim() || `${command} exited ${code}`));
    });
  });
}

async function probeDuration(file) {
  const output = await new Promise((resolve, reject) => {
    const child = spawn(
      "ffprobe",
      ["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", file],
      { stdio: ["ignore", "pipe", "pipe"] },
    );
    let stdout = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error("ffprobe timed out"));
    }, 10000);
    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });
    child.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code === 0) resolve(stdout.trim());
      else reject(new Error("ffprobe failed"));
    });
  });
  const duration = Number(output);
  if (!Number.isFinite(duration) || duration <= 0) throw new Error("bad duration");
  return duration;
}

export async function downloadBinary(url, timeoutMs = 20000) {
  let lastError = null;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, {
        signal: controller.signal,
        headers: { "User-Agent": "BookmarkSearchIndexer/1.0" },
      });
      if (!response.ok) {
        lastError = new Error(`HTTP ${response.status}`);
        if (response.status === 404 || response.status === 410) break;
        continue;
      }
      const buffer = Buffer.from(await response.arrayBuffer());
      if (!buffer.length) throw new Error("empty download");
      return buffer;
    } catch (error) {
      lastError = error;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastError || new Error("download failed");
}

async function extractVideoFrames(videoBuffer) {
  const dir = await mkdtemp(path.join(os.tmpdir(), "bookmark-frames-"));
  const videoPath = path.join(dir, "clip.mp4");
  try {
    await writeFile(videoPath, videoBuffer);
    const duration = await probeDuration(videoPath);
    const frames = [];
    for (const [index, pct] of FRAME_PCTS.entries()) {
      const stamp = Math.max(0, Math.min(duration * pct, Math.max(0, duration - 0.05)));
      const outPath = path.join(dir, `frame-${index}.jpg`);
      await run(
        "ffmpeg",
        ["-y", "-ss", stamp.toFixed(3), "-i", videoPath, "-frames:v", "1", "-update", "1", "-q:v", "3", outPath],
        20000,
      );
      frames.push(await readFile(outPath));
    }
    return frames;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export async function sampleBookmarkMedia(bookmark) {
  const media = bookmark.media || [];
  const frames = [];
  const video = media.find((item) => (item.type === "video" || item.type === "animated_gif") && item.url);
  if (video) {
    try {
      const buffer = await downloadBinary(video.url, 30000);
      const extracted = await extractVideoFrames(buffer);
      frames.push(...extracted.map((bytes) => ({ bytes, source: "video-frame" })));
    } catch {
      if (video.preview_image_url) {
        try {
          frames.push({ bytes: await downloadBinary(video.preview_image_url), source: "preview" });
        } catch {
          // Fall through to photos or a later preview.
        }
      }
    }
  }

  const photos = media.filter((item) => item.type === "photo" && item.url).slice(0, 3);
  for (const photo of photos) {
    try {
      frames.push({ bytes: await downloadBinary(photo.url), source: "photo" });
    } catch {
      // Skip broken photo URLs.
    }
  }

  if (!frames.length) {
    const preview = media.find((item) => item.preview_image_url)?.preview_image_url || media.find((item) => item.url)?.url;
    if (preview) {
      try {
        frames.push({ bytes: await downloadBinary(preview), source: "preview" });
      } catch {
        return [];
      }
    }
  }

  return frames.slice(0, 5);
}
