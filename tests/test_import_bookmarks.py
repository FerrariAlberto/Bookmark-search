import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.import_bookmarks import main, merge_bookmarks, normalize_bookmark, parse_payload


EXISTING = [
    {
        "id": "100",
        "url": "https://x.com/alice/status/100",
        "created_at": "2026-01-02T00:00:00.000Z",
        "text": "older existing",
        "author": {"id": "1", "name": "Alice", "username": "alice", "profile_image_url": ""},
        "quoted_post": None,
        "links": [],
        "media": [],
        "hashtags": [],
        "metrics": {
            "bookmark_count": 0,
            "impression_count": 0,
            "like_count": 0,
            "quote_count": 0,
            "reply_count": 0,
            "repost_count": 0,
        },
    },
    {
        "id": "90",
        "url": "https://x.com/bob/status/90",
        "created_at": "2026-01-01T00:00:00.000Z",
        "text": "oldest existing",
        "author": {"id": "2", "name": "Bob", "username": "bob", "profile_image_url": ""},
        "quoted_post": None,
        "links": [],
        "media": [],
        "hashtags": [],
        "metrics": {
            "bookmark_count": 0,
            "impression_count": 0,
            "like_count": 0,
            "quote_count": 0,
            "reply_count": 0,
            "repost_count": 0,
        },
    },
]


class ImportBookmarksTest(unittest.TestCase):
    def test_dedup_and_preserve_existing_order(self):
        incoming = [
            {"id": "100", "text": "duplicate", "created_at": "2026-02-01T00:00:00.000Z", "author": {"username": "alice"}},
            {"id": "300", "text": "newest", "created_at": "2026-03-02T00:00:00.000Z", "screen_name": "cara"},
            {"id": "200", "text": "middle", "created_at": "2026-03-01T00:00:00.000Z", "screen_name": "dan"},
        ]
        merged, added, skipped = merge_bookmarks(EXISTING, incoming)
        self.assertEqual(added, 2)
        self.assertEqual(skipped, 1)
        self.assertEqual([item["id"] for item in merged], ["300", "200", "100", "90"])
        self.assertEqual(merged[2]["text"], "older existing")
        self.assertEqual(merged[3]["text"], "oldest existing")

    def test_multiple_input_schemas(self):
        repo = parse_payload(json.dumps({"bookmarks": [EXISTING[0]]}))
        extension = parse_payload(
            json.dumps(
                [
                    {
                        "id_str": "555",
                        "full_text": "extension export",
                        "created_at": "Wed Dec 27 03:37:10 +0000 2026",
                        "screen_name": "erin",
                        "user": {"id_str": "9", "name": "Erin", "screen_name": "erin"},
                    }
                ]
            )
        )
        graphql = parse_payload(
            json.dumps(
                {
                    "data": {
                        "bookmark_timeline_v2": {
                            "timeline": {
                                "instructions": [
                                    {
                                        "entries": [
                                            {
                                                "content": {
                                                    "itemContent": {
                                                        "tweet_results": {
                                                            "result": {
                                                                "rest_id": "777",
                                                                "legacy": {
                                                                    "full_text": "graphql bookmark",
                                                                    "created_at": "Wed Dec 27 03:37:10 +0000 2026",
                                                                },
                                                                "core": {
                                                                    "user_results": {
                                                                        "result": {
                                                                            "rest_id": "8",
                                                                            "legacy": {"screen_name": "finn", "name": "Finn"},
                                                                        }
                                                                    }
                                                                },
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        ]
                                    }
                                ]
                            }
                        }
                    }
                }
            )
        )
        archive = parse_payload(
            'window.YTD.bookmark.part0 = [{"tweet": {"id": "888", "full_text": "archive bookmark", "created_at": "Wed Dec 27 03:37:10 +0000 2026"}}]'
        )
        urls = parse_payload("https://x.com/gina/status/999\n888\n")
        self.assertEqual(parse_payload("20"), ["20"])
        self.assertEqual(normalize_bookmark(repo[0])["id"], "100")
        self.assertEqual(normalize_bookmark(extension[0])["id"], "555")
        self.assertEqual(normalize_bookmark(extension[0])["created_at"], "2026-12-27T03:37:10.000Z")
        self.assertEqual(normalize_bookmark(graphql[0])["id"], "777")
        self.assertEqual(normalize_bookmark(graphql[0])["author"]["username"], "finn")
        self.assertEqual(normalize_bookmark(archive[0])["text"], "archive bookmark")
        self.assertEqual(urls, ["999", "888"])

    def test_zero_new_leaves_file_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bookmarks.json"
            original = json.dumps(EXISTING, ensure_ascii=False, indent=2) + "\n"
            path.write_text(original, encoding="utf-8")
            before = path.read_bytes()
            with patch("sys.stdout"):
                code = main(["--bookmarks", str(path), "--text", json.dumps([EXISTING[0]])])
            self.assertEqual(code, 0)
            self.assertEqual(path.read_bytes(), before)

    def test_url_fetch_uses_public_metadata(self):
        fetched = {
            "id": "4242",
            "url": "https://x.com/hank/status/4242",
            "created_at": "2026-04-01T00:00:00.000Z",
            "text": "fetched",
            "author": {"id": "3", "name": "Hank", "username": "hank", "profile_image_url": ""},
            "quoted_post": None,
            "links": [],
            "media": [],
            "hashtags": [],
            "metrics": {
                "bookmark_count": 0,
                "impression_count": 0,
                "like_count": 0,
                "quote_count": 0,
                "reply_count": 0,
                "repost_count": 0,
            },
        }
        with patch("scripts.import_bookmarks.fetch_tweet", return_value=fetched):
            merged, added, skipped = merge_bookmarks(EXISTING, ["https://x.com/hank/status/4242"])
        self.assertEqual(added, 1)
        self.assertEqual(skipped, 0)
        self.assertEqual(merged[0]["id"], "4242")
        self.assertEqual([item["id"] for item in merged[1:]], ["100", "90"])


if __name__ == "__main__":
    unittest.main()
