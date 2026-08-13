# Command Line: from modules.audio_output.config import AudioConfig
"""
Description: Configuration schema for audio output module.
Purpose: Defines settings for speech rate, volume, cooldown debouncing, and unknown filtering.
Contribution: Allows configurable behavior for speaker announcements.
"""
from pydantic import BaseModel, Field

class AudioConfig(BaseModel):
    enabled: bool = True
    rate: int = Field(default=150, description="Speech rate in words per minute")
    volume: float = Field(default=1.0, ge=0.0, le=1.0, description="Volume level from 0.0 to 1.0")
    cooldown_seconds: float = Field(
        default=300.0,
        ge=0.0,
        description="Minimum seconds (default 300s / 5 mins) between repeated name announcements for the same person"
    )
    announce_unknown: bool = Field(
        default=False,
        description="Whether to announce unknown faces (set to False so unregistered faces stay silent)"
    )
