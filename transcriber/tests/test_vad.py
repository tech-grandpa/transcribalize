"""Per-session Silero VAD state.

The real ONNX session is stateless: the caller passes the recurrent state and
audio context in and gets the next state back. These tests use a deterministic
stand-in with the same contract, so they run without PyTorch or ONNX Runtime.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import vad  # noqa: E402


class RecurrentStubSession:
    """Stateless session whose output depends on the full history it is fed."""

    def __init__(self):
        self.inputs = []

    def run(self, output_names, feeds):
        assert output_names is None
        x, state, sr = feeds["input"], feeds["state"], feeds["sr"]
        assert x.shape == (1, vad.CONTEXT_SAMPLES + vad.FRAME_SAMPLES)
        assert x.dtype == np.float32
        assert state.shape == vad.STATE_SHAPE and state.dtype == np.float32
        assert sr.dtype == np.int64 and int(sr) == vad.SAMPLE_RATE
        self.inputs.append(x.copy())
        new_state = (0.5 * state + np.abs(x).mean()).astype(np.float32)
        prob = 1.0 / (1.0 + np.exp(-(new_state.mean() * 20.0 - 2.0)))
        return [np.array([[prob]], dtype=np.float32), new_state]


@pytest.fixture()
def session(monkeypatch):
    stub = RecurrentStubSession()
    monkeypatch.setattr(vad, "_vad_session", stub)
    return stub


def pieces(seed, loudness, count=12, size=1600):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal(size) * loudness).astype(np.float32) for _ in range(count)]


def speech_probs(detector, audio_pieces):
    return [detector.process_chunk(piece)["speech_prob"] for piece in audio_pieces]


def test_sessions_share_model_but_not_state(session):
    first, second = vad.SileroVAD(), vad.SileroVAD()
    assert first.session is second.session is session
    first.process_chunk(pieces(0, 0.5, count=1)[0])
    assert not np.array_equal(first._state, second._state)
    assert first._state is not second._state


def test_interleaved_sessions_match_isolated_runs(session):
    loud, quiet = pieces(1, 0.6), pieces(2, 0.02)
    expected_loud = speech_probs(vad.SileroVAD(), loud)
    expected_quiet = speech_probs(vad.SileroVAD(), quiet)

    a, b = vad.SileroVAD(), vad.SileroVAD()
    got_loud, got_quiet = [], []
    for i, (loud_piece, quiet_piece) in enumerate(zip(loud, quiet)):
        got_loud.append(a.process_chunk(loud_piece)["speech_prob"])
        got_quiet.append(b.process_chunk(quiet_piece)["speech_prob"])
        if i == 5:
            # A session starting or resetting mid-stream used to reset the
            # shared model state of every other live session.
            vad.SileroVAD().reset()

    assert got_loud == expected_loud
    assert got_quiet == expected_quiet


def test_interleaved_chunkers_cut_at_isolated_boundaries(session):
    def boundaries(chunker, audio_pieces):
        return [len(chunk) for piece in audio_pieces for chunk in chunker.add_audio(piece)]

    # Alternate 1 s loud and 1 s silent stretches (100 ms pieces) so the stub
    # crosses the threshold and the chunker cuts on the silences.
    loud = [p for seed in range(3) for p in pieces(seed, 0.6, 10) + pieces(seed, 0.0, 10)]
    quiet = pieces(5, 0.01, len(loud))
    expected = (
        boundaries(vad.SmartChunker(), loud),
        boundaries(vad.SmartChunker(), quiet),
    )

    a, b = vad.SmartChunker(), vad.SmartChunker()
    got_a, got_b = [], []
    for loud_piece, quiet_piece in zip(loud, quiet):
        got_a += [len(c) for c in a.add_audio(loud_piece)]
        got_b += [len(c) for c in b.add_audio(quiet_piece)]
    assert (got_a, got_b) == expected
    assert expected[0]  # the stub actually produced VAD-driven chunks


def test_frames_carry_context_and_pad_the_tail(session):
    detector = vad.SileroVAD()
    audio = np.arange(1100, dtype=np.float32) / 1100
    detector.process_chunk(audio)

    first, second, third = session.inputs
    context = vad.CONTEXT_SAMPLES
    assert not first[0, :context].any()
    np.testing.assert_array_equal(first[0, context:], audio[:512])
    np.testing.assert_array_equal(second[0, :context], audio[512 - context:512])
    np.testing.assert_array_equal(third[0, context:context + 76], audio[1024:])
    assert not third[0, context + 76:].any()

    detector.reset()
    detector.process_chunk(audio[:512])
    assert not session.inputs[-1][0, :context].any()


def test_rejects_unsupported_sample_rate(session):
    with pytest.raises(ValueError, match="16000"):
        vad.SileroVAD(sample_rate=8000)
