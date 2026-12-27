# Bookmark Search

Static, mobile-first PWA for searching [Alberto's X bookmarks](https://ferrarialberto.github.io/Bookmark-search/) by meaning, including vague English or Italian queries against Japanese, Korean, Chinese, and English posts.

The site is fully static: no API keys, no backend. GitHub Pages hosts the built files under `/Bookmark-search/`.

## Architecture

1. `data/bookmarks.json` is the single source of truth (exported X bookmarks).
2. `scripts/build-index.mjs` reads that file, builds a searchable text field from `text`, `quoted_post`, link titles/descriptions, author name/username, and hashtags, then computes L2-normalized sentence embeddings with the quantized multilingual model `Xenova/paraphrase-multilingual-MiniLM-L12-v2` (`dtype: q8`) via `@huggingface/transformers`.
3. The build writes a compact index to `public/data/` (`search-index.json` + `embeddings.bin`) and copies `bookmarks.json` beside it.
4. The browser loads the index immediately and runs BM25/fuzzy keyword search on first paint. In the background it loads the same quantized model with Transformers.js (cached by the browser after the first visit), embeds the query, and re-ranks with a hybrid score: cosine similarity plus a keyword boost.
5. A service worker caches the app shell and bookmark index so the installed Android PWA opens quickly.

Rebuilds are deterministic: the same `data/bookmarks.json` produces the same document order, source hash, and embedding matrix. Quantized CPU inference is repeated until two consecutive vectors match, which keeps rebuilds stable.

## Run locally

```bash
npm ci
npm run icons
npm run build
npm run preview
```

Open `http://localhost:4173/Bookmark-search/`.

Keyword search works before the ~100 MB quantized model finishes downloading. After the status pill says **Semantic ready**, queries are re-ranked semantically.

To rebuild only the index after editing bookmarks:

```bash
npm run index
npm run verify:index
```

## Enable GitHub Pages

1. Open the repository **Settings → Pages**.
2. Set **Source** to **GitHub Actions**.
3. Push to `main` (or run the **Deploy GitHub Pages** workflow manually).

The workflow `.github/workflows/deploy-pages.yml` installs dependencies, caches the Hugging Face model directory, rebuilds the embedding index from `data/bookmarks.json`, builds the static site, and deploys with `actions/configure-pages`, `actions/upload-pages-artifact`, and `actions/deploy-pages`.

## Updating bookmarks

Replace or regenerate `data/bookmarks.json` and push to `main`. The Pages workflow rebuilds embeddings from that file and redeploys. No other index files need to be edited by hand.

## Verification

```bash
npm run build
npm run verify:index
npm run preview
# in another terminal, with Chrome available:
npm run verify:browser
```

`verify:index` checks that all 99 bookmarks have valid normalized embeddings and that cross-lingual queries such as “OpenCV heatmap 3D model”, “pet grooming dynamic fur”, and “Blender manga character expressions” rank the matching Korean, Chinese, and Japanese posts near the top.
