"""Integration tests for the SELENE voice turn with simulated external I/O."""

from __future__ import annotations

import asyncio
import signal
import wave
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from isaac.config.settings import get_settings
from isaac.interfaces import voice_repl
from isaac.multimodal import voice
from isaac.multimodal.voice import audio_io, stt, tts

FAREWELL = "The moon will be here when you return."


@pytest.mark.parametrize("tts_status", ["available", "missing", "network_error"])
def test_voice_turn_routes_speech(monkeypatch, capsys, tts_status):
    monkeypatch.setattr(get_settings(), "identity_profile", "selene")
    raw_question = "Celene, what is PipeWire?"
    question = "SELENE, what is PipeWire?"
    answer = "PipeWire manages audio on Linux."
    samples = np.zeros(1600, dtype=np.float32)
    recorded_paths = []

    def transcribe(path: str, *, local_only: bool) -> str:
        assert local_only
        recorded_paths.append(Path(path))
        with wave.open(path, "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getnchannels() == 1
            assert wav.getnframes() == len(samples)
        return raw_question

    async def stream(state, *, stream_mode):
        assert stream_mode == "values"
        assert state["messages"][-1] == HumanMessage(content=question)
        assert state["response_language"] == "English only"
        yield {**state, "messages": [*state["messages"], AIMessage(content=answer)]}

    capture = Mock(return_value=samples)
    compiled = Mock(astream=Mock(side_effect=stream))
    synthesis = AsyncMock(
        side_effect=[OSError("offline"), "audio", "audio"]
        if tts_status == "network_error"
        else None,
        return_value="audio",
    )
    playback = AsyncMock(side_effect=lambda _audio, on_start: on_start())
    inputs = iter(["", "", "/q"] if tts_status == "network_error" else ["", "/q"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr(audio_io, "is_audio_available", lambda: True)
    monkeypatch.setattr(audio_io, "record_until_silence", capture)
    monkeypatch.setattr(voice, "is_stt_available", lambda *, local_only: local_only)
    monkeypatch.setattr(voice, "is_tts_available", lambda: tts_status != "missing")
    monkeypatch.setattr(stt, "get_stt", lambda: Mock(transcribe=transcribe))
    monkeypatch.setattr(tts, "get_tts", lambda: Mock(synthesize_pcm=synthesis))
    monkeypatch.setattr(audio_io, "play_pcm", playback)
    monkeypatch.setattr(voice_repl, "build_graph", lambda: compiled)
    monkeypatch.setattr("isaac.tools.register_all_tools", Mock())
    monkeypatch.setattr("isaac.nodes.computer_use.shutdown_ui_executor", Mock())

    assert voice_repl.run_voice_repl() == 0

    output = capsys.readouterr().out
    assert f">>> {raw_question}" in output
    assert question in output
    assert "[SELENE] Voice REPL" in output
    assert f"[SELENE] {answer}" in output
    assert FAREWELL in output
    assert all(not path.exists() for path in recorded_paths)
    if tts_status == "missing":
        playback.assert_not_awaited()
        assert "text-only" in output
    elif tts_status == "network_error":
        assert "TTS failed: offline" in output
        assert capture.call_count == compiled.astream.call_count == 2
        assert [call.args[0] for call in synthesis.await_args_list] == [answer, answer, FAREWELL]
        assert playback.await_count == 2
    else:
        assert [call.args[0] for call in synthesis.await_args_list] == [answer, FAREWELL]
        assert playback.await_count == 2


@pytest.mark.parametrize(
    ("hands_free", "trigger", "profile"),
    [
        (True, "spoken", "selene"),
        (False, "spoken", "selene"),
        (False, "/q", "selene"),
        (False, "Ctrl+C", "selene"),
        (True, "Ctrl+C", "selene"),
        (True, "Ctrl+C during reply", "selene"),
        (False, "EOF", "selene"),
        (False, "spoken", "isaac"),
    ],
)
def test_active_voice_exit(monkeypatch, capsys, hands_free, trigger, profile):
    monkeypatch.setattr(get_settings(), "identity_profile", profile)
    events = []
    samples = np.zeros(1600, dtype=np.float32)
    inputs = iter([trigger if trigger == "/q" else ""])
    active_reply = trigger == "Ctrl+C during reply"
    reply_playing = asyncio.Event()

    def read_input(_):
        if trigger == "Ctrl+C":
            raise KeyboardInterrupt
        if trigger == "EOF":
            raise EOFError
        return next(inputs)

    def record(**_):
        events.append("microphone closed")
        return samples

    async def capture(echo_gate, _settings):
        try:
            if trigger == "spoken" or active_reply:
                yield audio_io.CaptureEvent(0)
                yield audio_io.CaptureEvent(0, audio=samples)
            if active_reply:
                await reply_playing.wait()
            if trigger.startswith("Ctrl+C"):
                asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
            await asyncio.Event().wait()
        finally:
            events.append("microphone closed")

    async def stream(state, *, stream_mode):
        yield {**state, "messages": [*state["messages"], AIMessage(content="Previous reply.")]}

    async def synthesize(text):
        if text == "Previous reply.":
            assert active_reply
            return "previous audio"
        assert text == FAREWELL
        events.append("synthesized")
        return "farewell audio"

    async def play(audio, on_start):
        on_start()
        if audio == "previous audio":
            reply_playing.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append("previous playback stopped")
        assert audio == "farewell audio"
        events.append("playback started")
        await asyncio.sleep(0)
        events.append("playback finished")

    transcript = "Selene, quit!" if profile == "selene" else "quit"
    transcribe = Mock(return_value="Some question" if active_reply else transcript)
    compiled = Mock(astream=Mock(side_effect=stream))
    monkeypatch.setattr("builtins.input", read_input)
    monkeypatch.setattr(audio_io, "is_audio_available", lambda: True)
    monkeypatch.setattr(audio_io, "record_until_silence", record)
    monkeypatch.setattr(audio_io, "capture_utterances", capture)
    monkeypatch.setattr(voice, "is_stt_available", lambda *, local_only: local_only)
    monkeypatch.setattr(voice, "is_tts_available", lambda: True)
    monkeypatch.setattr(stt, "get_stt", lambda: Mock(transcribe=transcribe))
    monkeypatch.setattr(tts, "get_tts", lambda: Mock(synthesize_pcm=synthesize))
    monkeypatch.setattr(audio_io, "play_pcm", play)
    monkeypatch.setattr(voice_repl, "build_graph", lambda: compiled)
    monkeypatch.setattr("isaac.tools.register_all_tools", Mock())
    monkeypatch.setattr(
        "isaac.nodes.computer_use.shutdown_ui_executor", lambda: events.append("session closed")
    )

    assert voice_repl.run_voice_repl(hands_free=hands_free) == 0

    assert compiled.astream.call_count == int(active_reply)
    assert transcribe.call_count == int(trigger == "spoken" or active_reply)
    output = capsys.readouterr().out
    farewell = profile == "selene" and trigger != "EOF"
    expected = ["microphone closed"] if trigger == "spoken" or hands_free else []
    if active_reply:
        expected.append("previous playback stopped")
    if farewell:
        expected.extend(["synthesized", "playback started", "playback finished"])
    assert events == [*expected, "session closed"]
    assert output.count(FAREWELL) == int(farewell)
    assert ("Goodbye." in output) == (profile == "isaac")
