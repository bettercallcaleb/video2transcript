import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from yt_dlp.utils import DownloadError
from video2transcript_cohere import QWEN_LANGUAGES, qwen_language, detected_qwen_languages, speech_chunk_indices, qwen_vad_chunks
from types import SimpleNamespace

from video2transcript import main, reddit_access_denied, select_backend, assign_speaker, split_speakers, download_ranges, atomic_write, bili_audio_urls, bili_identity, parse_subtitles, stamp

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

    def test_qwen_languages(self):
        self.assertEqual(len(QWEN_LANGUAGES), 30)
        self.assertEqual(qwen_language("ja"), "Japanese")
        self.assertEqual(qwen_language("yue"), "Cantonese")
        self.assertIsNone(qwen_language("auto"))
        self.assertEqual(detected_qwen_languages("Japanese, English,Japanese, unknown"), ["ja", "en", "und"])
        self.assertEqual(detected_qwen_languages(""), [])
        args = SimpleNamespace(backend="qwen", device="auto", language="ja", diarize=False, compute_type=None, model=None, word_timestamps=False)
        for code in [*QWEN_LANGUAGES, "auto"]:
            args.language = code
            self.assertEqual(select_backend(args, True, False, True), "qwen")
        args.language = "xx"
        with self.assertRaises(ValueError):
            select_backend(args, True, False, True)
        with self.assertRaises(ValueError):
            qwen_language("xx")
        args.backend = "auto"
        args.language = "auto"
        self.assertEqual(select_backend(args, True, True, True), "whisper")
        args.language = "yue"
        self.assertEqual(select_backend(args, True, True, True), "whisper")

    def test_reddit_denial(self):
        error = DownloadError("HTTP Error 403: Forbidden")
        for url in ("https://www.reddit.com/r/a/s/b", "https://redd.it/a", "https://v.redd.it/a"):
            self.assertTrue(reddit_access_denied(url, error))
        self.assertFalse(reddit_access_denied("https://reddit.com.example.com/a", error))
        self.assertFalse(reddit_access_denied("https://reddit.com/a", DownloadError("Video unavailable: post 403123")))
        self.assertFalse(reddit_access_denied("https://reddit.com/a", RuntimeError("403")))

    def test_reddit_fallback_provenance(self):
        source = "https://www.reddit.com/r/a/s/b"
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "alternate.wav"
            media.touch()
            out = Path(tmp) / "out.json"
            with patch("video2transcript.load_url", side_effect=DownloadError("HTTP 403")), patch("video2transcript.transcribe", return_value=([{"start": 0, "end": 1, "text": "hello"}], "mock", "en", [])) as asr:
                self.assertEqual(main([source, "--fallback-source", str(media), "--format", "json", "-o", str(out)]), 0)
                result = json.loads(out.read_text())
                self.assertEqual(result["source"], source)
                self.assertEqual(result["actual_source"], str(media))
                self.assertEqual(asr.call_args.args[0], media)
                out.unlink()
                self.assertEqual(main([source, "-o", str(out)]), 1)
                self.assertFalse(out.exists())
                self.assertEqual(asr.call_count, 1)

    def test_fallback_only_on_reddit_access_denial(self):
        source = "https://www.reddit.com/r/a/s/b"
        alternate = "https://example.com/video.mp4"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.txt"
            row = {"start": 0, "end": 1, "text": "hello"}
            with patch("video2transcript.load_url", return_value=("title", "id", [row], "captions", None)) as load:
                self.assertEqual(main([source, "--fallback-source", alternate, "-o", str(out)]), 0)
                self.assertEqual(load.call_count, 1)
                self.assertNotIn("Actual source:", out.read_text())
            with patch("video2transcript.load_url", side_effect=[DownloadError("authentication is required"), ("alt", "id", None, None, Path(tmp)/"audio.wav")]) as load, patch("video2transcript.transcribe", return_value=([row], "mock", "en", [])):
                self.assertEqual(main([source, "--fallback-source", alternate, "-o", str(out)]), 0)
                self.assertFalse(load.call_args.kwargs["allow_captions"])
                self.assertIn("Actual source: " + alternate, out.read_text())
            with patch("video2transcript.load_url", side_effect=DownloadError("Video unavailable")) as load:
                self.assertEqual(main([source, "--fallback-source", alternate, "-o", str(out)]), 1)
                self.assertEqual(load.call_count, 1)
            with patch("video2transcript.load_url", return_value=("title", "id", None, None, Path(tmp)/"audio.wav")) as load, patch("video2transcript.transcribe", side_effect=DownloadError("HTTP 403")):
                self.assertEqual(main([source, "--fallback-source", alternate, "-o", str(out)]), 1)
                self.assertEqual(load.call_count, 1)

    def test_vad_chunk_boundaries(self):
        self.assertEqual(speech_chunk_indices([], 960001), set())
        self.assertEqual(speech_chunk_indices([{"start": 0, "end": 480000}], 960001), {0})
        self.assertEqual(speech_chunk_indices([{"start": 480000, "end": 480001}], 960001), {1})
        self.assertEqual(speech_chunk_indices([{"start": 479999, "end": 480001}], 960001), {0, 1})
        self.assertEqual(speech_chunk_indices([{"start": 960000, "end": 960002}], 960001), {2})
        self.assertEqual(speech_chunk_indices([{"start": 960001, "end": 960002}], 960001), set())

    def test_vad_policy(self):
        import numpy as np
        audio = np.zeros(960001, dtype=np.float32)
        with patch("faster_whisper.vad.get_speech_timestamps", return_value=[{"start": 960000, "end": 960001}]) as vad:
            selected, signature = qwen_vad_chunks(audio)
            self.assertEqual(selected, {2})
            self.assertEqual(signature["speech_chunks"], [2])
            self.assertEqual(signature["options"]["min_speech_duration_ms"], 0)
            self.assertEqual(signature["options"]["speech_pad_ms"], 0)
            self.assertIs(vad.call_args.args[0], audio)

    def test_vad_explicit_routing(self):
        args = SimpleNamespace(backend="qwen", device="auto", language="ja", diarize=False, compute_type=None, model=None, qwen_vad=True)
        self.assertEqual(select_backend(args, True, False, True), "qwen")
        for backend in ("auto", "whisper", "cohere", "nano"):
            args.backend = backend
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
