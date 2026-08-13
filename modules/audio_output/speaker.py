# Command Line: from modules.audio_output import AudioSpeaker
"""
Description: Asynchronous Text-to-Speech (TTS) speaker engine.
Purpose: Reads out registered user names via speaker/earphones when detected in frame.
Contribution: Provides non-blocking, debounced audio announcements while keeping unregistered faces silent.
"""
import sys
import time
import queue
import threading
import subprocess
import logging
from typing import List, Dict, Optional
from common.schemas import RecognitionResult
from modules.audio_output.config import AudioConfig

logger = logging.getLogger("face_ar_system.audio_output")

class AudioSpeaker:
    def __init__(self, config: Optional[AudioConfig] = None):
        self.config = config or AudioConfig()
        self._speech_queue: queue.Queue = queue.Queue()
        self._last_announced: Dict[str, float] = {}
        self._running: bool = True
        self._backend = None
        self._engine = None

        if self.config.enabled:
            self._worker_thread = threading.Thread(target=self._speech_loop, daemon=True)
            self._worker_thread.start()
            logger.info("AudioSpeaker non-blocking background thread started.")

    def _init_tts(self):
        """Initializes multi-backend TTS engine (pyttsx3, Windows SAPI5, or PowerShell fallback)."""
        # 1. Initialize Windows COM threading if on Windows
        if sys.platform == "win32":
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

        # 2. Try pyttsx3 primary backend
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', self.config.rate)
            engine.setProperty('volume', self.config.volume)
            self._backend = "pyttsx3"
            self._engine = engine
            logger.info("AudioSpeaker initialized using pyttsx3 engine.")
            return
        except Exception as e:
            logger.debug(f"pyttsx3 backend initialization notice: {e}")

        # 3. Try Windows SAPI5 direct COM backend
        if sys.platform == "win32":
            try:
                import pythoncom
                import win32com.client
                pythoncom.CoInitialize()
                sapi_voice = win32com.client.Dispatch("SAPI.SpVoice")
                self._backend = "sapi5"
                self._engine = sapi_voice
                logger.info("AudioSpeaker initialized using Windows SAPI5 COM engine.")
                return
            except Exception as e:
                logger.debug(f"SAPI5 backend initialization notice: {e}")

        # 4. Fallback to PowerShell / CLI TTS
        if sys.platform == "win32":
            self._backend = "powershell"
            logger.info("AudioSpeaker using Windows PowerShell speech fallback.")
        else:
            self._backend = "log_only"
            logger.warning("No TTS backend available. Audio announcements will be logged only.")

    def _speech_loop(self):
        """Background thread worker that processes speech queue non-blockingly."""
        self._init_tts()

        while self._running:
            try:
                text = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if text is None or not self._running:
                break

            logger.info(f"Audio Announcement: Announcing name '{text}' via speaker/earphones.")

            try:
                if self._backend == "pyttsx3" and self._engine:
                    self._engine.say(text)
                    self._engine.runAndWait()
                elif self._backend == "sapi5" and self._engine:
                    self._engine.Speak(text)
                elif self._backend == "powershell":
                    cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')"
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
            except Exception as err:
                logger.error(f"Error during TTS audio playback ({self._backend}): {err}")

            self._speech_queue.task_done()

    def speak_name(self, name: str) -> bool:
        """
        Queues a name for text-to-speech announcement if debouncing cooldown period has elapsed.
        Returns True if queued, False if suppressed by cooldown/disabled.
        """
        if not self.config.enabled or not name:
            return False

        now = time.time()
        last_time = self._last_announced.get(name, 0.0)

        if (now - last_time) >= self.config.cooldown_seconds:
            self._last_announced[name] = now
            self._speech_queue.put(name)
            return True

        return False

    def process_recognition_results(self, results: List[RecognitionResult]):
        """
        Evaluates frame recognition results.
        Announces registered user names and ignores unregistered/unknown faces.
        """
        if not self.config.enabled or not results:
            return

        for res in results:
            # Check if person is registered in database
            if res.identity is not None and res.identity.strip() and res.identity != "Unknown":
                self.speak_name(res.identity)
            elif self.config.announce_unknown:
                # Only if explicitly configured (default is False, so unregistered faces stay silent)
                self.speak_name("Unknown person")

    def stop(self):
        """Stops the background speech worker thread cleanly."""
        self._running = False
        self._speech_queue.put(None)
        if hasattr(self, '_worker_thread') and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        logger.info("AudioSpeaker worker thread stopped.")
