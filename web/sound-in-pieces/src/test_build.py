"""Static studio checks without private assets or npm installation."""
from pathlib import Path
import tempfile
import unittest

import build


class StaticBuildTests(unittest.TestCase):
    def test_committed_build_reproduces_without_private_sources(self):
        generated, config, version = build.render_site()
        self.assertRegex(version, r"^[0-9a-f]{16}$")
        for name, content in generated.items():
            with self.subTest(name=name):
                self.assertEqual(build.read(build.SITE / name), content)
        self.assertEqual(build.read(build.PROJECT / "vercel.json"), config)

    def test_cache_version_changes_for_any_asset_and_worker_logic(self):
        assets = {"a.txt": b"a", "img/private-looking.webp": b"data"}
        version = build.content_version(assets, "worker")
        self.assertEqual(build.content_version(dict(reversed(list(assets.items()))), "worker"), version)
        self.assertNotEqual(build.content_version({**assets, "img/private-looking.webp": b"new"}, "worker"), version)
        self.assertNotEqual(build.content_version(assets, "worker-2"), version)

    def test_inventory_normalizes_text_line_endings_and_excludes_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "site.js").write_bytes(b"one\r\ntwo\r\n")
            (root / "sw.js").write_text("stale")
            (root / ".DS_Store").touch()
            (root / "pending.tmp").touch()
            files = build.asset_inventory(root, {"index.html": "<html></html>"})
            self.assertEqual(files, {"site.js": b"one\ntwo\n", "index.html": b"<html></html>"})

    def test_missing_referenced_asset_fails_before_build(self):
        generated, _, _ = build.render_site()
        assets = build.asset_inventory(build.SITE, generated)
        assets.pop("img/hero-1400.webp")
        import json
        with self.assertRaisesRegex(FileNotFoundError, "img/hero-1400.webp"):
            build.validate_assets(assets, json.loads(generated["manifest.webmanifest"]))

    def test_source_markers_must_be_unique_and_ordered(self):
        self.assertEqual(build.extract_segment("before A contents B after", "A", "B"), "A contents ")
        for text in ("A A B", "B A", "A"):
            with self.assertRaises(ValueError):
                build.extract_segment(text, "A", "B")

    def test_local_url_handling(self):
        self.assertIsNone(build.local_asset("https://example.com/image.png"))
        self.assertIsNone(build.local_asset("#board"))
        self.assertEqual(build.local_asset("img/hero.webp?v=2"), "img/hero.webp")
        self.assertEqual(build.local_asset("/"), "index.html")
        for path in ("../private.txt", "img/%2e%2e/private.txt", "img\\file"):
            with self.assertRaises(ValueError):
                build.local_asset(path)


if __name__ == "__main__":
    unittest.main()
