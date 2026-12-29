#!/usr/bin/env python3
"""Merge newly exported X bookmarks into data/bookmarks.json."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BOOKMARKS = ROOT / "data" / "bookmarks.json"
STATUS_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:x|twitter|vxtwitter|fxtwitter)\.com/(?:#!/)?(?:i/web/)?(?:[^/\s]+/)?status(?:es)?/(\d+)",
    re.I,
)
ID_RE = re.compile(r"^\d{1,25}$")
YTD_RE = re.compile(r"^\s*window\.YTD\.[\w.]+\s*=\s*", re.I)
HASHTAG_RE = re.compile(r"#(\w+)", re.U)
USER_AGENT = "Mozilla/5.0 (compatible; BookmarkSearchImport/1.0)"


def warn(message: str) -> None:
    print(message, file=sys.stderr)


def syndication_token(tweet_id: str) -> str:
    value = (int(tweet_id) / 1e15) * math.pi
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    whole = int(value)
    frac = value - whole
    digits = []
    if whole == 0:
        digits.append("0")
    while whole:
        whole, rem = divmod(whole, 36)
        digits.append(alphabet[rem])
    rendered = "".join(reversed(digits))
    if frac:
        rendered += "."
        for _ in range(12):
            frac *= 36
            digit = int(frac)
            rendered += alphabet[digit]
            frac -= digit
    return re.sub(r"(0+|\.)", "", rendered)


def http_json(url: str) -> dict | list | None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return None


def iso_date(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        stamp = float(value)
        if stamp > 1e12:
            stamp /= 1000
        return datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    text = str(value).strip()
    if re.fullmatch(r"\d{10,13}", text):
        return iso_date(int(text))
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%a %b %d %H:%M:%S %z %Y",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            parsed = datetime.strptime(text, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    except ValueError:
        return text


def as_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def tweet_id_of(item) -> str:
    if item is None:
        return ""
    if isinstance(item, (int, float)):
        return str(int(item))
    if isinstance(item, str):
        text = item.strip()
        match = STATUS_RE.search(text)
        if match:
            return match.group(1)
        if ID_RE.fullmatch(text):
            return text
        return ""
    if not isinstance(item, dict):
        return ""
    for key in ("id", "id_str", "rest_id", "tweet_id", "tweetId"):
        value = item.get(key)
        if value and ID_RE.fullmatch(str(value)):
            return str(value)
    for key in ("url", "tweet_url", "expanded_url", "permalink"):
        found = tweet_id_of(item.get(key))
        if found:
            return found
    legacy = item.get("legacy")
    if isinstance(legacy, dict):
        return tweet_id_of(legacy)
    tweet = item.get("tweet")
    if isinstance(tweet, dict):
        return tweet_id_of(tweet)
    return ""


def best_mp4(variants) -> str:
    best = ""
    best_rate = -1
    for variant in variants or []:
        if not isinstance(variant, dict):
            continue
        url = variant.get("url") or ""
        content = variant.get("content_type") or variant.get("contentType") or ""
        if "mp4" not in content and not url.endswith(".mp4") and ".mp4?" not in url:
            continue
        rate = as_int(variant.get("bitrate") or variant.get("bit_rate"))
        if rate >= best_rate:
            best = url
            best_rate = rate
    return best


def normalize_media_item(raw) -> dict | None:
    if not isinstance(raw, dict):
        if isinstance(raw, str) and raw.startswith("http"):
            kind = "video" if ".mp4" in raw else "photo"
            return {"type": kind, "url": raw, "preview_image_url": None, "alt_text": None}
        return None
    kind = (raw.get("type") or raw.get("media_type") or "").lower()
    if kind in {"animated_gif", "gif"}:
        kind = "animated_gif"
    elif kind in {"video"}:
        kind = "video"
    else:
        kind = "photo" if kind in {"", "photo", "image"} else kind
    video_info = raw.get("video_info") or raw.get("videoInfo") or {}
    variants = video_info.get("variants") or raw.get("variants") or raw.get("formats") or []
    url = raw.get("url") or raw.get("media_url_https") or raw.get("media_url") or ""
    preview = raw.get("preview_image_url") or raw.get("thumbnail_url") or raw.get("media_url_https")
    if kind in {"video", "animated_gif"}:
        mp4 = best_mp4(variants) or (url if ".mp4" in url else "")
        if not mp4:
            return None
        url = mp4
        preview = preview or raw.get("media_url_https") or raw.get("media_url")
    elif not url:
        return None
    if kind == "photo":
        preview = raw.get("preview_image_url")
    alt = raw.get("alt_text") or raw.get("ext_alt_text") or raw.get("altText")
    return {
        "type": kind if kind in {"photo", "video", "animated_gif"} else "photo",
        "url": url,
        "preview_image_url": preview,
        "alt_text": alt,
    }


def collect_media(item: dict) -> list:
    buckets = []
    for key in ("media", "photos", "videos"):
        value = item.get(key)
        if isinstance(value, list):
            buckets.extend(value)
        elif isinstance(value, dict):
            buckets.extend(value.get("all") or [])
            buckets.extend(value.get("photos") or [])
            buckets.extend(value.get("videos") or [])
    extended = item.get("extended_entities") or item.get("extendedEntities") or {}
    if isinstance(extended, dict):
        buckets.extend(extended.get("media") or [])
    entities = item.get("entities") or {}
    if isinstance(entities, dict):
        buckets.extend(entities.get("media") or [])
    legacy = item.get("legacy") if isinstance(item.get("legacy"), dict) else {}
    if legacy:
        buckets.extend(collect_media(legacy))
    seen = set()
    media = []
    for raw in buckets:
        normalized = normalize_media_item(raw)
        if not normalized or normalized["url"] in seen:
            continue
        seen.add(normalized["url"])
        media.append(normalized)
    return media


def author_of(item: dict) -> dict:
    user = item.get("author") or item.get("user") or item.get("core", {}).get("user_results", {}).get("result") or {}
    if isinstance(user, dict) and isinstance(user.get("legacy"), dict):
        legacy = user["legacy"]
        user = {**legacy, "id": user.get("rest_id") or legacy.get("id_str"), "username": legacy.get("screen_name")}
    if not isinstance(user, dict):
        user = {}
    username = (
        user.get("username")
        or user.get("screen_name")
        or item.get("screen_name")
        or item.get("username")
        or item.get("user_screen_name")
        or ""
    )
    name = user.get("name") or item.get("name") or item.get("user_name") or username
    avatar = (
        user.get("profile_image_url")
        or user.get("profile_image_url_https")
        or user.get("avatar_url")
        or item.get("profile_image_url")
        or ""
    )
    if avatar.endswith("_200x200.jpg"):
        avatar = avatar.replace("_200x200.jpg", "_normal.jpg")
    return {
        "id": str(user.get("id") or user.get("id_str") or user.get("rest_id") or item.get("user_id") or ""),
        "name": name or "",
        "username": username or "",
        "profile_image_url": avatar or "",
    }


def links_of(item: dict, text: str) -> list:
    links = []
    raw_links = item.get("links")
    if isinstance(raw_links, list):
        for link in raw_links:
            if isinstance(link, str):
                links.append({"url": link, "title": None, "description": None})
            elif isinstance(link, dict) and link.get("url"):
                links.append(
                    {
                        "url": link.get("expanded_url") or link.get("url"),
                        "title": link.get("title"),
                        "description": link.get("description"),
                    }
                )
    entities = item.get("entities") or (item.get("legacy") or {}).get("entities") or {}
    for link in entities.get("urls") or []:
        url = link.get("expanded_url") or link.get("url")
        if url and not any(existing["url"] == url for existing in links):
            links.append({"url": url, "title": link.get("title"), "description": link.get("description")})
    if not links:
        for match in re.findall(r"https://t\.co/\w+", text or ""):
            links.append({"url": match, "title": None, "description": None})
            break
        links = [link for link in links if "t.co/" not in link["url"]]
    return links


def quoted_of(item: dict) -> dict | None:
    quoted = item.get("quoted_post") or item.get("quoted_status") or item.get("quoted_tweet") or item.get("quote")
    if not isinstance(quoted, dict):
        return None
    if isinstance(quoted.get("legacy"), dict) or quoted.get("tweet"):
        quoted = quoted.get("tweet") or quoted
    qid = tweet_id_of(quoted)
    author = author_of(quoted)
    text = quoted.get("text") or quoted.get("full_text") or (quoted.get("legacy") or {}).get("full_text") or ""
    if not qid and not text:
        return None
    return {
        "id": qid,
        "text": text,
        "author_name": quoted.get("author_name") or author.get("name") or None,
        "author_username": quoted.get("author_username") or author.get("username") or None,
        "created_at": iso_date(quoted.get("created_at") or (quoted.get("legacy") or {}).get("created_at")),
    }


def normalize_bookmark(item) -> dict | None:
    if isinstance(item, str):
        tweet_id = tweet_id_of(item)
        return {"id": tweet_id, "_needs_fetch": True} if tweet_id else None
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("tweet"), dict) and not item.get("text") and not item.get("full_text"):
        merged = dict(item["tweet"])
        merged.setdefault("id", item["tweet"].get("id") or item["tweet"].get("id_str"))
        item = merged
    if isinstance(item.get("legacy"), dict) and not item.get("full_text") and not item.get("text"):
        legacy = dict(item["legacy"])
        legacy["rest_id"] = item.get("rest_id") or legacy.get("id_str")
        if item.get("core"):
            legacy["core"] = item["core"]
        item = legacy
    tweet_id = tweet_id_of(item)
    if not tweet_id:
        return None
    text = item.get("text") or item.get("full_text") or ""
    if isinstance(item.get("raw_text"), dict) and item["raw_text"].get("text"):
        text = item["raw_text"]["text"]
    author = author_of(item)
    created = iso_date(item.get("created_at") or item.get("date") or item.get("created_timestamp"))
    hashtags = item.get("hashtags")
    if not isinstance(hashtags, list):
        entities = item.get("entities") or {}
        hashtags = [tag.get("text") for tag in entities.get("hashtags") or [] if isinstance(tag, dict) and tag.get("text")]
    if not hashtags:
        hashtags = HASHTAG_RE.findall(text or "")
    metrics_src = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
    metrics = {
        "bookmark_count": as_int(metrics_src.get("bookmark_count") or metrics_src.get("bookmarks")),
        "impression_count": as_int(metrics_src.get("impression_count") or metrics_src.get("views") or metrics_src.get("view_count")),
        "like_count": as_int(metrics_src.get("like_count") or metrics_src.get("favorite_count") or metrics_src.get("likes")),
        "quote_count": as_int(metrics_src.get("quote_count") or metrics_src.get("quotes")),
        "reply_count": as_int(metrics_src.get("reply_count") or metrics_src.get("replies") or metrics_src.get("reply_count")),
        "repost_count": as_int(metrics_src.get("repost_count") or metrics_src.get("retweet_count") or metrics_src.get("retweets")),
    }
    username = author.get("username") or "i"
    url = f"https://x.com/{username}/status/{tweet_id}"
    normalized = {
        "id": tweet_id,
        "url": url,
        "created_at": created,
        "text": text or "",
        "author": author,
        "quoted_post": quoted_of(item),
        "links": links_of(item, text or ""),
        "media": collect_media(item),
        "hashtags": hashtags,
        "metrics": metrics,
    }
    if not normalized["text"] and not normalized["author"]["username"] and not normalized["media"]:
        normalized["_needs_fetch"] = True
    return normalized


def from_syndication(payload: dict) -> dict | None:
    if not isinstance(payload, dict) or payload.get("__typename") == "TweetTombstone":
        return None
    user = payload.get("user") or {}
    media = []
    for detail in payload.get("mediaDetails") or []:
        media.append(detail)
    item = {
        "id": payload.get("id_str") or payload.get("id"),
        "text": payload.get("text") or payload.get("full_text") or "",
        "created_at": payload.get("created_at"),
        "user": user,
        "mediaDetails": media,
        "entities": payload.get("entities") or {},
        "favorite_count": payload.get("favorite_count"),
        "conversation_count": payload.get("conversation_count"),
        "quoted_tweet": payload.get("quoted_tweet"),
    }
    if media:
        item["extended_entities"] = {"media": media}
    normalized = normalize_bookmark(item)
    if normalized:
        normalized.pop("_needs_fetch", None)
    return normalized


def from_vxtwitter(payload: dict) -> dict | None:
    if not isinstance(payload, dict):
        return None
    media = []
    for entry in payload.get("media_extended") or []:
        media.append(entry)
    item = {
        "id": payload.get("tweetID") or payload.get("id"),
        "text": payload.get("text") or "",
        "created_at": payload.get("date") or payload.get("date_epoch"),
        "user_screen_name": payload.get("user_screen_name"),
        "user_name": payload.get("user_name"),
        "user_id": payload.get("user_id"),
        "profile_image_url": payload.get("user_profile_image_url"),
        "media": media,
        "likes": payload.get("likes"),
        "replies": payload.get("replies"),
        "retweets": payload.get("retweets"),
        "quoted_tweet": payload.get("qrt"),
        "url": payload.get("tweetURL"),
    }
    normalized = normalize_bookmark(item)
    if normalized:
        normalized.pop("_needs_fetch", None)
    return normalized


def from_fxtwitter(payload: dict) -> dict | None:
    tweet = payload.get("tweet") if isinstance(payload, dict) else None
    if not isinstance(tweet, dict):
        return None
    normalized = normalize_bookmark(tweet)
    if normalized:
        normalized.pop("_needs_fetch", None)
        if tweet.get("raw_text", {}).get("text"):
            normalized["text"] = tweet["raw_text"]["text"]
    return normalized


def fetch_tweet(tweet_id: str) -> dict | None:
    token = syndication_token(tweet_id)
    syndication = http_json(f"https://cdn.syndication.twimg.com/tweet-result?id={tweet_id}&token={token}&lang=en")
    if isinstance(syndication, dict):
        normalized = from_syndication(syndication)
        if normalized and normalized.get("text"):
            return normalized
    vx = http_json(f"https://api.vxtwitter.com/Twitter/status/{tweet_id}")
    vx_normalized = from_vxtwitter(vx) if isinstance(vx, dict) else None
    fx = http_json(f"https://api.fxtwitter.com/status/{tweet_id}")
    fx_normalized = from_fxtwitter(fx) if isinstance(fx, dict) else None
    if fx_normalized and (fx_normalized.get("text") or fx_normalized.get("author", {}).get("username")):
        if vx_normalized and not fx_normalized.get("media") and vx_normalized.get("media"):
            fx_normalized["media"] = vx_normalized["media"]
        return fx_normalized
    if vx_normalized and (vx_normalized.get("text") or vx_normalized.get("author", {}).get("username")):
        return vx_normalized
    warn(f"Skipping unreachable or protected tweet {tweet_id}")
    return None


def walk_graphql(node, found: list) -> None:
    if isinstance(node, list):
        for child in node:
            walk_graphql(child, found)
        return
    if not isinstance(node, dict):
        return
    result = node.get("tweet_results", {}).get("result") if isinstance(node.get("tweet_results"), dict) else None
    if isinstance(result, dict):
        tweet = result.get("tweet") if isinstance(result.get("tweet"), dict) else result
        if tweet_id_of(tweet):
            found.append(tweet)
            return
    if tweet_id_of(node) and (node.get("full_text") or node.get("text") or node.get("legacy")):
        found.append(node)
        return
    for value in node.values():
        if isinstance(value, (dict, list)):
            walk_graphql(value, found)


def parse_payload(raw: str) -> list:
    text = raw.strip()
    if not text:
        return []
    if YTD_RE.match(text):
        text = YTD_RE.sub("", text).strip()
        if text.endswith(";"):
            text = text[:-1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        items = []
        for line in text.splitlines():
            line = line.strip().strip(",")
            if not line or line.startswith("#"):
                continue
            tweet_id = tweet_id_of(line)
            if tweet_id:
                items.append(tweet_id)
        return items
    if isinstance(data, (str, int)):
        return [str(data)]
    if isinstance(data, dict) and isinstance(data.get("bookmarks"), list):
        data = data["bookmarks"]
    if isinstance(data, list) and data and all(isinstance(item, str) for item in data):
        return data
    if isinstance(data, dict) and ("data" in data or "bookmark_timeline" in json.dumps(data)[:200] or "instructions" in data):
        found = []
        walk_graphql(data, found)
        if found:
            return found
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        found = []
        walk_graphql(data, found)
        return found or [data]
    return []


def load_existing(path: Path) -> list:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("bookmarks") or []
    if not isinstance(data, list):
        raise SystemExit(f"{path} is not a bookmark array")
    return data


def merge_bookmarks(existing: list, incoming: list) -> tuple[list, int, int]:
    known = {str(item.get("id")) for item in existing if isinstance(item, dict) and item.get("id")}
    fresh = []
    skipped = 0
    seen_new = set()
    for raw in incoming:
        normalized = normalize_bookmark(raw)
        if not normalized:
            skipped += 1
            continue
        if normalized.get("_needs_fetch") or not normalized.get("text"):
            fetched = fetch_tweet(normalized["id"])
            if not fetched:
                skipped += 1
                continue
            normalized = fetched
        tweet_id = str(normalized["id"])
        if tweet_id in known or tweet_id in seen_new:
            skipped += 1
            continue
        normalized.pop("_needs_fetch", None)
        seen_new.add(tweet_id)
        fresh.append(normalized)
    fresh.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return fresh + existing, len(fresh), skipped


def read_inputs(paths: list[Path], pasted: str) -> list:
    items = []
    for path in paths:
        items.extend(parse_payload(path.read_text(encoding="utf-8")))
    if pasted.strip():
        items.extend(parse_payload(pasted))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import X bookmarks into data/bookmarks.json")
    parser.add_argument("--bookmarks", type=Path, default=DEFAULT_BOOKMARKS)
    parser.add_argument("--input", action="append", default=[], type=Path)
    parser.add_argument("--text", default="")
    parser.add_argument("--imports-dir", type=Path, default=ROOT / "imports")
    args = parser.parse_args(argv)

    paths = list(args.input)
    if not paths and not args.text.strip() and args.imports_dir.exists():
        paths = sorted(args.imports_dir.glob("*.json"))
    existing = load_existing(args.bookmarks)
    incoming = read_inputs(paths, args.text)
    merged, added, skipped = merge_bookmarks(existing, incoming)
    if added:
        args.bookmarks.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"added": added, "skipped": skipped, "total": len(existing) + added}
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
