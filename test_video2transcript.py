import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace

from video2transcript import select_backend, assign_speaker, split_speakers, download_ranges, atomic_write, bili_audio_urls, bili_identity, parse_subtitles, stamp

class Tests(unittest.TestCase):
    def test_backend_selection(self):
        args = SimpleNamespace(backend="auto", device="auto", language="zh", diarize=False, compute_type=None, model=None)
        self.assertEqual(select_backend(args, True, True), "cohere")
        self.assertEqual(select_backend(args, False, True), "whisper")
        self.assertEqual(select_backend(args, True, False), "whisper")
        args.model = "large-v3"
        self.assertEqual(select_backend(args, True, True), "whisper")
        args.model = None
        args.diarize = True
        self.assertEqual(select_backend(args, True, True), "whisper")
        args.diarize = False
        args.backend = "nano"
        self.assertEqual(select_backend(args, True, True), "nano")
        with self.assertRaises(RuntimeError):
            select_backend(args, True, False)
        args.language = "auto"
        with self.assertRaises(ValueError):
            select_backend(args, True, True)

    def test_qwen_selection(self):
        args = SimpleNamespace(backend="auto", device="auto", language="zh", diarize=False, compute_type=None, model=None, word_timestamps=False, checkpoint_dir=None)
        self.assertEqual(select_backend(args, True, True, True), "qwen")
        self.assertEqual(select_backend(args, True, False, True), "qwen")
        self.assertEqual(select_backend(args, True, True, False), "cohere")
        args.language = "en"
        self.assertEqual(select_backend(args, True, True, True), "cohere")
        args.language = "zh"
        args.word_timestamps = True
        self.assertEqual(select_backend(args, True, True, True), "cohere")
        args.word_timestamps = False
        args.checkpoint_dir = Path("old-checkpoint")
        self.assertEqual(select_backend(args, True, True, True), "cohere")
        args.backend = "qwen"
        self.assertEqual(select_backend(args, True, True, True), "qwen")
        with self.assertRaises(RuntimeError):
            select_backend(args, True, True, False)
        args.word_timestamps = True
        with self.assertRaises(ValueError):
            select_backend(args, True, True, True)
        args.word_timestamps = False
        args.device = "cpu"
        with self.assertRaises(ValueError):
            select_backend(args, True, True, True)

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

    def test_range_download(self):
        session = Mock()
        def get(url, **kwargs):
            start, end = map(int, kwargs["headers"]["Range"][6:].split("-"))
            end = min(end, 9)
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.status_code = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/10"}
            response.iter_content.return_value = [b"0123456789"[start:end+1]]
            return response
        session.get.side_effect = get
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "audio.m4a"
            download_ranges(session, "https://example.test/media", path, {}, 4)
            self.assertEqual(path.read_bytes(), b"0123456789")
            self.assertEqual(session.get.call_count, 3)

    def test_truncated_range(self):
        session = Mock()
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 0-3/4"}
        response.iter_content.return_value = [b"12"]
        session.get.return_value = response
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                download_ranges(session, "https://example.test/media", Path(root) / "audio", {}, 4)

    def test_speaker_assignment(self):
        turns = [{"start": 0, "end": 1, "speaker": "A"},
                 {"start": 1, "end": 2, "speaker": "B"}]
        self.assertEqual(assign_speaker(0.1, 0.5, turns), "A")
        self.assertEqual(assign_speaker(0.8, 1.2, turns), "AMBIGUOUS")
        self.assertEqual(assign_speaker(3, 4, turns), "UNKNOWN")

    def test_split_speakers(self):
        turns = [{"start": 0, "end": 1, "speaker": "A"},
                 {"start": 1, "end": 2, "speaker": "B"}]
        words = [SimpleNamespace(start=0.1, end=0.5, word=" Hello"),
                 SimpleNamespace(start=0.5, end=0.9, word=" there"),
                 SimpleNamespace(start=1.1, end=1.5, word=" Hi")]
        row = {"start": 0, "end": 2, "text": "Hello there Hi"}
        result = split_speakers(row, words, turns)
        self.assertEqual([(r["speaker"], r["text"]) for r in result],
                         [("A", "Hello there"), ("B", "Hi")])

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
