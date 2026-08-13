# Command Line: from modules.audio_output import AudioSpeaker, AudioConfig
"""
Description: Package initializer for audio feedback / TTS module.
Purpose: Exports AudioSpeaker engine and AudioConfig schema.
Contribution: Provides audio output functionality to announce recognized user names.
"""
from modules.audio_output.config import AudioConfig
from modules.audio_output.speaker import AudioSpeaker

__all__ = ["AudioConfig", "AudioSpeaker"]
