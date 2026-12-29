// Paste this into the DevTools console on https://x.com/i/bookmarks
// It scrolls the page, collects visible posts, and copies JSON you can upload to imports/.
(async () => {
  const seen = new Map();
  const grab = () => {
    for (const article of document.querySelectorAll("article")) {
      const link = [...article.querySelectorAll('a[href*="/status/"]')]
        .map((anchor) => anchor.href)
        .find((href) => /\/status\/\d+/.test(href));
      const id = link && link.match(/status\/(\d+)/)?.[1];
      if (!id || seen.has(id)) continue;
      const user = link.match(/x\.com\/([^/]+)\/status/)?.[1] || "";
      const text = article.querySelector('[data-testid="tweetText"]')?.innerText || "";
      const time = article.querySelector("time")?.getAttribute("datetime") || "";
      seen.set(id, {
        id,
        url: `https://x.com/${user}/status/${id}`,
        created_at: time,
        text,
        author: { id: "", name: user, username: user, profile_image_url: "" },
        quoted_post: null,
        links: [],
        media: [],
        hashtags: [...text.matchAll(/#(\w+)/g)].map((match) => match[1]),
        metrics: {
          bookmark_count: 0,
          impression_count: 0,
          like_count: 0,
          quote_count: 0,
          reply_count: 0,
          repost_count: 0,
        },
      });
    }
  };
  let stable = 0;
  while (stable < 4) {
    const before = seen.size;
    grab();
    window.scrollTo(0, document.body.scrollHeight);
    await new Promise((resolve) => setTimeout(resolve, 900));
    stable = seen.size === before ? stable + 1 : 0;
  }
  const payload = JSON.stringify([...seen.values()], null, 2);
  await navigator.clipboard.writeText(payload);
  console.log(`Copied ${seen.size} bookmarks. Save them as imports/new-bookmarks.json.`);
})();
