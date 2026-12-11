import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from yt_dlp.utils import DownloadError
from video2transcript_cohere import QWEN_LANGUAGES, qwen_language, detected_qwen_languages, speech_chunk_indices, qwen_vad_chunks
from types import SimpleNamespace

from video2transcript import main, reddit_access_denied, select_backend, assign_speaker, split_speakers, download_ranges, atomic_write, bili_audio_urls, bili_identity, parse_subtitles, stamp

from video2transcript import diarization_backend, transcribe_whisper, transcribe, nemotron_turns
from video2transcript_nemotron import assign_segment_speaker, validate_turns

class NemotronTests(unittest.TestCase):
    def args(self, **kwargs):
        return SimpleNamespace(**dict(dict(diarize=True, diarization_backend=None, num_speakers=None,
            speaker_threshold=None, diarization_models=None, device="cuda", gpu_index=0, compute_type=None,
            model="small", language="en", backend="whisper", word_timestamps=False, checkpoint_dir=None), **kwargs))

    def test_legacy_routing(self):
        self.assertEqual(diarization_backend(self.args()), "nemotron")
        self.assertEqual(diarization_backend(self.args(num_speakers=2)), "sherpa")
        self.assertEqual(diarization_backend(self.args(diarization_backend="sherpa")), "sherpa")

    def test_overlap(self):
        a = {"start":0, "end":0.6, "speaker":"SPEAKER_01"}
        b = {"start":0.6, "end":1, "speaker":"SPEAKER_02"}
        self.assertEqual(assign_segment_speaker(0,1,[a]), "SPEAKER_01")
        self.assertEqual(assign_segment_speaker(0,1,[a,b]), "AMBIGUOUS")
        self.assertEqual(assign_segment_speaker(0,2,[a,a]), "UNKNOWN")
        self.assertEqual(assign_segment_speaker(2,3,[a]), "UNKNOWN")
        self.assertEqual(assign_segment_speaker(0,0,[a]), "UNKNOWN")

    def test_validate_turns(self):
        a = {"start":1, "end":2, "speaker":"SPEAKER_01"}
        b = {"start":0, "end":1, "speaker":"SPEAKER_02"}
        self.assertEqual(validate_turns([a,b]), [b,a])
        for value in [None, [dict(a,end=float("nan"))], [dict(a,end=0)], [dict(a,speaker="SPEAKER_09")]]:
            with self.assertRaises(ValueError):
                validate_turns(value)

    def test_independent_asr_and_same_gpu(self):
        seg = SimpleNamespace(start=0.,end=1.,text=" Hello world. ")
        turn = {"start":0,"end":1,"speaker":"SPEAKER_01"}
        with patch("faster_whisper.WhisperModel") as model, patch("video2transcript.nemotron_turns",return_value=[turn]) as diar:
            model.return_value.transcribe.return_value = ([seg],SimpleNamespace(language="en"))
            args=self.args(gpu_index=3)
            rows, method, _, turns=transcribe_whisper(Path("audio.wav"),args)
            self.assertEqual(model.call_args.kwargs["device_index"],3)
            self.assertEqual(diar.call_args.args[1].gpu_index,3)
            self.assertEqual(rows,[{"start":0.,"end":1.,"text":"Hello world.","speaker":"SPEAKER_01"}])
            self.assertEqual(turns,[turn])
            self.assertIn("52a432672732425e4c19765b9fec9b5810e6f4ba",method)
            options=model.return_value.transcribe.call_args.kwargs.copy()
            plain=transcribe_whisper(Path("audio.wav"),self.args(diarize=False,gpu_index=3))[0]
            self.assertEqual(options,model.return_value.transcribe.call_args.kwargs)
            self.assertEqual(plain,[{k:v for k,v in rows[0].items() if k!="speaker"}])
            self.assertEqual(diar.call_count,1)

    def test_failure_no_fallback(self):
        with patch("video2transcript.nemotron_turns",side_effect=RuntimeError("failure")), patch("faster_whisper.WhisperModel") as model:
            with self.assertRaisesRegex(RuntimeError,"failure"):
                transcribe_whisper(Path("audio.wav"),self.args())
            model.assert_not_called()
        with self.assertRaisesRegex(ValueError,"CUDA"):
            transcribe_whisper(Path("audio.wav"),self.args(device="cpu"))

    def test_gpu_default_all_backends(self):
        for backend in ("qwen","cohere","nano"):
            args=self.args(backend=backend,diarize=False,gpu_index=None)
            with patch("ctranslate2.get_cuda_device_count",return_value=2), patch("video2transcript.select_backend",return_value=backend), patch("video2transcript.subprocess.run") as run:
                def fake_run(cmd,**kw):
                    Path(cmd[3]).write_text('[{"start":0,"end":1,"text":"hi"}]')
                run.side_effect=fake_run
                transcribe(Path("audio.wav"),args)
                cmd=run.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--gpu-index")+1],"0")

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
