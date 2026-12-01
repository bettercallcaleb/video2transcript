import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from video2transcript import atomic_write, bili_audio_urls, bili_identity, parse_subtitles, stamp

class Tests(unittest.TestCase):
    def test_bili(self):
        info = {"webpage_url": "https://www.bilibili.com/video/BV123?p=2"}
        self.assertEqual(bili_identity("", info), ("BV123", 2))

    def test_cdn(self):
        session = Mock()
        view = Mock()
        view.json.return_value = {"code": 0, "data": [{"cid": 42}]}
        play = Mock()
        play.json.return_value = {"code": 0, "data": {"dash": {"audio": [
            {"bandwidth": 1, "baseUrl": "https://a.test/1", "backupUrl": ["https://b.test/1"]}]}}}
        session.get.side_effect = [view, play]
        self.assertEqual(list(bili_audio_urls("BV123", 1, session)), ["https://a.test/1", "https://b.test/1"])

    def test_json(self):
        rows = parse_subtitles(json.dumps({"body": [{"from": 1, "to": 2, "content": "你好"}]}), "json")
        self.assertEqual(rows[0]["text"], "你好")

    def test_json3(self):
        rows = parse_subtitles('{"events":[{"tStartMs":1000,"dDurationMs":2000,"segs":[{"utf8":"hello"}]}]}', "json3")
        self.assertEqual(rows[0]["end"], 3)

    def test_vtt(self):
        rows = parse_subtitles("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n<b>Hello</b>\n\n", "vtt")
        self.assertEqual(rows, [{"start": 1.0, "end": 3.0, "text": "Hello"}])

    def test_stamp(self):
        self.assertEqual(stamp(3661.123), "01:01:01.123")

    def test_write(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sub" / "test.txt"
            atomic_write(path, "你好")
            self.assertEqual(path.read_text(), "你好")

if __name__ == "__main__":
    unittest.main()
