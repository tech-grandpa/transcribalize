"""Voice Activity Detection using Silero VAD."""

import threading
from collections import deque
from pathlib import Path

import numpy as np

# Silero VAD v6 (MIT), vendored so the service needs neither PyTorch nor a
# download at runtime. Source and checksum: assets/LICENSE-silero-vad.txt.
MODEL_PATH = Path(__file__).resolve().parent / "assets" / "silero_vad.onnx"

# Silero VAD's streaming contract at 16 kHz: 512-sample frames, each prefixed
# with the last 64 samples of the previous frame, plus a (2, 1, 128) RNN state.
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
STATE_SHAPE = (2, 1, 128)

# The ONNX Runtime session holds only the model weights and is shared by all
# live sessions. Recurrent state lives in each SileroVAD instance instead, so
# concurrent sessions never read or reset each other's state.
_vad_session = None
_vad_session_lock = threading.Lock()


def get_vad_session():
    """Get or initialize the shared Silero VAD ONNX Runtime session."""
    global _vad_session

    if _vad_session is None:
        with _vad_session_lock:
            if _vad_session is None:
                try:
                    import onnxruntime

                    print("Loading Silero VAD model (ONNX)...")
                    # Same settings as Silero's own ONNX wrapper: one CPU
                    # thread per call, which is plenty for 512-sample frames.
                    options = onnxruntime.SessionOptions()
                    options.inter_op_num_threads = 1
                    options.intra_op_num_threads = 1
                    _vad_session = onnxruntime.InferenceSession(
                        str(MODEL_PATH),
                        sess_options=options,
                        providers=["CPUExecutionProvider"],
                    )
                    print("Silero VAD model loaded")
                except Exception as e:
                    print(f"Failed to load Silero VAD: {e}")
                    raise RuntimeError(
                        "VAD model initialization failed. Ensure onnxruntime is "
                        f"installed and {MODEL_PATH} is present."
                    ) from e

    return _vad_session


class SileroVAD:
    """
    Voice Activity Detector using Silero VAD.
    
    Designed for real-time streaming: processes audio in chunks and
    detects speech boundaries for optimal transcription chunking.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 100,
    ):
        """
        Initialize VAD.
        
        Args:
            sample_rate: Audio sample rate (must be 16000 for Silero)
            threshold: Speech probability threshold (0-1)
            min_speech_duration_ms: Minimum speech segment duration
            min_silence_duration_ms: Silence duration to end speech segment
            speech_pad_ms: Padding around speech segments
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Silero VAD streaming requires {SAMPLE_RATE} Hz audio")
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms

        # Shared, stateless model session; per-instance state below
        self.session = get_vad_session()
        self._sr = np.array(sample_rate, dtype=np.int64)

        # State for streaming
        self.reset()

    def reset(self):
        """Reset VAD state for a new session."""
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        self.is_speaking = False
        self.speech_start_sample = 0
        self.silence_samples = 0
        self.current_speech_samples = 0
    
    def _ms_to_samples(self, ms: int) -> int:
        """Convert milliseconds to samples."""
        return int(ms * self.sample_rate / 1000)

    def _speech_prob(self, frame: np.ndarray) -> float:
        """Run one 512-sample frame through the model, advancing this instance's state."""
        x = np.concatenate([self._context, frame.reshape(1, FRAME_SAMPLES)], axis=1)
        out, self._state = self.session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -CONTEXT_SAMPLES:]
        return float(out[0, 0])

    def process_chunk(self, audio: np.ndarray) -> dict:
        """
        Process an audio chunk and detect speech activity.
        
        Args:
            audio: Float32 audio samples [-1, 1]
            
        Returns:
            Dict with:
                - is_speech: bool, whether chunk contains speech
                - speech_prob: float, speech probability
                - should_segment: bool, whether to end current segment
                - segment_end_sample: int, where to cut if segmenting
        """
        audio = np.asarray(audio, dtype=np.float32)

        # Get speech probability
        # Silero expects 512 samples at a time for 16kHz
        probs = []

        for i in range(0, len(audio), FRAME_SAMPLES):
            chunk = audio[i:i + FRAME_SAMPLES]
            if len(chunk) < FRAME_SAMPLES:
                # Pad with zeros
                chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))

            probs.append(self._speech_prob(chunk))
        
        avg_prob = sum(probs) / len(probs) if probs else 0.0
        is_speech = avg_prob >= self.threshold
        
        result = {
            "is_speech": is_speech,
            "speech_prob": avg_prob,
            "should_segment": False,
            "segment_end_sample": 0,
        }
        
        chunk_samples = len(audio)
        
        if is_speech:
            self.silence_samples = 0
            
            if not self.is_speaking:
                # Speech started
                self.is_speaking = True
                self.speech_start_sample = 0
                self.current_speech_samples = chunk_samples
            else:
                # Speech continuing
                self.current_speech_samples += chunk_samples
        else:
            if self.is_speaking:
                # Silence during speech
                self.silence_samples += chunk_samples
                
                min_silence = self._ms_to_samples(self.min_silence_duration_ms)
                min_speech = self._ms_to_samples(self.min_speech_duration_ms)
                
                if self.silence_samples >= min_silence and self.current_speech_samples >= min_speech:
                    # End of speech segment
                    result["should_segment"] = True
                    result["segment_end_sample"] = self.current_speech_samples
                    
                    # Reset for next segment
                    self.is_speaking = False
                    self.current_speech_samples = 0
                    self.silence_samples = 0
        
        return result


class SmartChunker:
    """
    Smart audio chunking based on VAD for optimal transcription.
    
    Accumulates audio and chunks on speech boundaries rather than
    fixed time intervals, improving transcription accuracy.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        min_chunk_duration: float = 1.0,
        max_chunk_duration: float = 10.0,
        vad_threshold: float = 0.5,
    ):
        """
        Initialize chunker.
        
        Args:
            sample_rate: Audio sample rate
            min_chunk_duration: Minimum chunk duration in seconds
            max_chunk_duration: Maximum chunk duration in seconds
            vad_threshold: VAD speech probability threshold
        """
        self.sample_rate = sample_rate
        self.min_chunk_samples = int(min_chunk_duration * sample_rate)
        self.max_chunk_samples = int(max_chunk_duration * sample_rate)
        
        # VAD for speech boundary detection
        self.vad = SileroVAD(
            sample_rate=sample_rate,
            threshold=vad_threshold,
        )
        
        # Use deque instead of concatenating arrays
        self._audio_chunks: deque[np.ndarray] = deque()
        self._total_samples: int = 0
    
    def reset(self):
        """Reset chunker state."""
        self._audio_chunks.clear()
        self._total_samples = 0
        self.vad.reset()
    
    def _get_buffer(self) -> np.ndarray:
        """Materialize buffer only when needed."""
        if not self._audio_chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(list(self._audio_chunks))
    
    def _clear_buffer(self):
        """Clear the buffer after extracting a chunk."""
        self._audio_chunks.clear()
        self._total_samples = 0
    
    def add_audio(self, audio: np.ndarray) -> list[np.ndarray]:
        """
        Add audio and return any complete chunks.
        
        Args:
            audio: Float32 audio samples [-1, 1]
            
        Returns:
            List of audio chunks ready for transcription
        """
        self._audio_chunks.append(audio)
        self._total_samples += len(audio)
        
        chunks = []
        
        # Process VAD on new audio
        vad_result = self.vad.process_chunk(audio)
        
        # Check if we should create a chunk
        should_chunk = False
        
        if vad_result["should_segment"] and self._total_samples >= self.min_chunk_samples:
            # VAD detected end of speech
            should_chunk = True
        elif self._total_samples >= self.max_chunk_samples:
            # Max duration reached
            should_chunk = True
        
        if should_chunk:
            chunk = self._get_buffer()
            self._clear_buffer()
            chunks.append(chunk)
        
        return chunks
    
    def flush(self) -> np.ndarray | None:
        """
        Get any remaining audio in buffer.
        
        Returns:
            Remaining audio or None if buffer is too short
        """
        if self._total_samples >= self.min_chunk_samples:
            chunk = self._get_buffer()
            self._clear_buffer()
            return chunk
        return None
