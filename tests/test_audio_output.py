import time
import pytest
from common.schemas import BBox, RecognitionResult
from modules.audio_output.config import AudioConfig
from modules.audio_output.speaker import AudioSpeaker

def test_audio_config_defaults():
    cfg = AudioConfig()
    assert cfg.enabled is True
    assert cfg.announce_unknown is False
    assert cfg.cooldown_seconds == 300.0  # 5 minutes default

def test_speaker_unregistered_silent():
    """Verify that unregistered/unknown persons do NOT produce audio output."""
    cfg = AudioConfig(enabled=True, announce_unknown=False, cooldown_seconds=300.0)
    speaker = AudioSpeaker(cfg)

    # 1. Test None identity
    res_none = RecognitionResult(
        bbox=BBox(xmin=0, ymin=0, xmax=10, ymax=10, score=0.9),
        identity=None,
        confidence=0.8,
        timestamp=time.time()
    )
    speaker.process_recognition_results([res_none])
    assert speaker._speech_queue.qsize() == 0

    # 2. Test "Unknown" identity
    res_unknown = RecognitionResult(
        bbox=BBox(xmin=0, ymin=0, xmax=10, ymax=10, score=0.9),
        identity="Unknown",
        confidence=0.8,
        timestamp=time.time()
    )
    speaker.process_recognition_results([res_unknown])
    assert speaker._speech_queue.qsize() == 0

    speaker.stop()

def test_speaker_5_minute_timer_reannouncement():
    """Verify 5-minute cooldown rule for same identity going out of frame and returning."""
    cfg = AudioConfig(enabled=True, announce_unknown=False, cooldown_seconds=300.0) # 5 mins
    speaker = AudioSpeaker(cfg)

    start_time = 1000.0

    # 1. First detection of Alice at T=1000 -> queued
    speaker._last_announced["Alice"] = 0.0
    queued = speaker.speak_name("Alice")
    assert queued is True

    # 2. Alice leaves frame and re-enters 2 minutes later (T+120s) -> suppressed (< 5 mins)
    speaker._last_announced["Alice"] = start_time
    # Simulate current time T = start_time + 120s
    original_time = time.time
    try:
        time.time = lambda: start_time + 120.0
        queued_2min = speaker.speak_name("Alice")
        assert queued_2min is False  # Within 5 minutes, suppressed!

        # 3. Alice leaves frame and re-enters 5.1 minutes later (T+306s) -> re-announced!
        time.time = lambda: start_time + 306.0
        queued_5min = speaker.speak_name("Alice")
        assert queued_5min is True  # Over 5 minutes, re-announced out loud!
    finally:
        time.time = original_time

    speaker.stop()

def test_speaker_process_recognition_results():
    """Verify processing list of mixed results."""
    cfg = AudioConfig(enabled=True, announce_unknown=False, cooldown_seconds=300.0)
    speaker = AudioSpeaker(cfg)

    results = [
        RecognitionResult(bbox=BBox(0, 0, 10, 10, 0.9), identity=None, confidence=0.5, timestamp=time.time()),
        RecognitionResult(bbox=BBox(20, 20, 30, 30, 0.9), identity="Charlie", confidence=0.9, timestamp=time.time()),
        RecognitionResult(bbox=BBox(40, 40, 50, 50, 0.9), identity="Unknown", confidence=0.4, timestamp=time.time()),
    ]

    speaker.process_recognition_results(results)
    # Only "Charlie" should be in last_announced map
    assert "Charlie" in speaker._last_announced
    assert None not in speaker._last_announced
    assert "Unknown" not in speaker._last_announced

    speaker.stop()
