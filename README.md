# Bookmark Search

Static, mobile-first PWA for searching [Alberto's X bookmarks](https://ferrarialberto.github.io/Bookmark-search/) by meaning and by what the images actually show.

The site is fully static: no API keys, no backend. GitHub Pages hosts the built files under `/Bookmark-search/`.

## Architecture

1. `data/bookmarks.json` is the single source of truth (exported X bookmarks).
2. `scripts/build-index.mjs` rebuilds the search index from that file:
   - multilingual text embeddings with `Xenova/paraphrase-multilingual-MiniLM-L12-v2` (`q8`)
   - visual embeddings and zero-shot `visual_tags` with `Xenova/clip-vit-base-patch32` (`q8`) for photo URLs and video/GIF thumbnails
3. Incremental caches live in `.cache/index/` and `data/index-cache/`, keyed by bookmark `id` plus text/media hashes. Unchanged bookmarks are reused, so adding one new bookmark only embeds that item.
4. The browser loads the index immediately and runs BM25/fuzzy keyword search across post text, quotes, links, hashtags, alt text, and visual tags. In the background it loads the same quantized text and CLIP text models, then re-ranks with a hybrid score.
5. Results are paginated 40 cards at a time. A service worker caches the app shell and index.

## Run locally

```bash
npm ci
npm run icons
npm run build
npm run preview
```

Open `http://localhost:4173/Bookmark-search/`.

Keyword search, including visual tags, works before the models finish downloading. After the status pill says **Search ready**, queries are re-ranked with text and visual similarity.

To rebuild only the index after editing bookmarks:

```bash
npm run index
npm run verify:index
```

A second `npm run index` should reuse the cache and finish in a few seconds.

## Enable GitHub Pages

1. Open the repository **Settings → Pages**.
2. Set **Source** to **GitHub Actions**.
3. Push to `main` (or run the **Deploy GitHub Pages** workflow manually).

The workflow `.github/workflows/deploy-pages.yml` installs dependencies, caches the Hugging Face models and incremental index, rebuilds from `data/bookmarks.json`, builds the static site, and deploys with `actions/configure-pages`, `actions/upload-pages-artifact`, and `actions/deploy-pages`. It runs only on pushes to `main` and `workflow_dispatch`.

## Updating bookmarks

Replace or regenerate `data/bookmarks.json` and push to `main`. The Pages workflow rebuilds only new or changed bookmarks and redeploys.

## Verification

```bash
npm run build
npm run verify:index
npm run preview
npm run verify:browser
```

`verify:index` checks that all bookmarks have valid embeddings and that queries such as “fire”, “OpenCV heatmap 3D model”, and “pet grooming dynamic fur” rank the expected posts near the top.
