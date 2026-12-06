#!/usr/bin/env python3
"""Native Nemotron-3 streaming diarization over WebSocket.

``nemo-speech serve`` 0.3.0 exposes diarization only as a ``POST`` of a complete
recording; its realtime socket is ASR with speaker tags. The SDK, however, has a
standalone streaming diarization ABI (``nemo_speech_diar_stream_*`` in
``diar.h``), so this service wraps that ABI in the WebSocket contract the
meeting-note client already speaks (``tools/diar-web/live_diarization.py``):

    <- session.ready  {sample_rate, format, channels, max_audio_bytes}
    -> PCM16 little-endian mono 16 kHz frames (binary)
    <- audio.ack      {processed_until}
    <- diarization.update {start, end, segments: [{start, end, speaker}]}
    -> {"type": "audio.end"}
    <- final diarization.update + {"type": "diarization.done", "duration"}

The model is loaded once and shared by every connection; compute is serialized
under a lock because the C ABI streams are single-threaded.
"""

from __future__ import annotations

import array
import asyncio
import ctypes
import json
import os
import sys
from ctypes import (POINTER, Structure, byref, c_char_p, c_double, c_float,
                    c_int32, c_int64, c_size_t, c_void_p)
from http import HTTPStatus

import numpy as np
import websockets

LIB = os.environ.get(
    "NEMO_SPEECH_LIB", "/opt/nemo-speech/lib/libnemo_speech_asr_c.so"
)
SAMPLE_RATE = 16000
PATH = "/v1/audio/diarizations/stream"


# --------------------------------------------------------------------------
# Configuration (env wins over the shared conf.json, same as run_diar.py)
# --------------------------------------------------------------------------
def _load_conf() -> dict:
    path = (
        os.environ.get("MEETING_NOTE_CONF")
        or os.environ.get("MEETILY_CONF")
        or "/etc/meetily/conf.json"
    )
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data.get("diar") or {}
    except (OSError, ValueError):
        return {}


CONF = _load_conf()


def _value(key: str, default: str = "") -> str:
    return os.environ.get(key) or str(CONF.get(key, default) or default)


MODEL_PATH = _value("DIAR_MODEL")
DEVICE = _value("DIAR_DEVICE", "cuda").lower()
PRESET = os.environ.get("DIAR_STREAM_PRESET", "v3-streaming") or None
PORT = int(os.environ.get("DIAR_STREAM_PORT", "8090"))
GPU = 0 if DEVICE.startswith("cuda") else -1


# --------------------------------------------------------------------------
# C ABI (nemo_speech/diar.h)
# --------------------------------------------------------------------------
class DiarCfg(Structure):
    _fields_ = [
        ("size", c_size_t),
        ("model_path", c_char_p),
        ("gpu", c_int32),
        ("preset", c_char_p),
        ("chunk_frames", c_int32),
        ("right_context_frames", c_int32),
        ("left_context_frames", c_int32),
        ("fifo_frames", c_int32),
        ("spkcache_frames", c_int32),
        ("update_period_frames", c_int32),
    ]


class SegCfg(Structure):
    _fields_ = [
        ("size", c_size_t),
        ("onset", c_float),
        ("offset", c_float),
        ("pad_onset_sec", c_double),
        ("pad_offset_sec", c_double),
        ("min_gap_sec", c_double),
        ("min_duration_sec", c_double),
    ]


class Seg(Structure):
    _fields_ = [
        ("start_time", c_double),
        ("end_time", c_double),
        ("speaker", c_int32),
    ]


def _bind(lib: ctypes.CDLL) -> None:
    lib.nemo_speech_diar_create.restype = c_int32
    lib.nemo_speech_diar_create.argtypes = [POINTER(DiarCfg), POINTER(c_void_p)]
    lib.nemo_speech_diar_destroy.argtypes = [c_void_p]
    lib.nemo_speech_diar_num_speakers.restype = c_int32
    lib.nemo_speech_diar_num_speakers.argtypes = [c_void_p]
    lib.nemo_speech_diar_seconds_per_frame.restype = c_double
    lib.nemo_speech_diar_seconds_per_frame.argtypes = [c_void_p]
    lib.nemo_speech_diar_stream_open.restype = c_int32
    lib.nemo_speech_diar_stream_open.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.nemo_speech_diar_stream_push_f32.restype = c_int32
    lib.nemo_speech_diar_stream_push_f32.argtypes = [
        c_void_p, POINTER(c_float), c_size_t, c_int32
    ]
    lib.nemo_speech_diar_stream_finish.restype = c_int32
    lib.nemo_speech_diar_stream_finish.argtypes = [c_void_p]
    lib.nemo_speech_diar_stream_close.argtypes = [c_void_p]
    lib.nemo_speech_diar_segments.restype = c_int32
    lib.nemo_speech_diar_segments.argtypes = [
        c_void_p, POINTER(SegCfg), POINTER(Seg), c_size_t, POINTER(c_size_t)
    ]
    lib.nemo_speech_asr_last_error.restype = c_char_p


def _error(lib: ctypes.CDLL, status: int) -> str:
    message = lib.nemo_speech_asr_last_error()
    return f"status={status} error={message.decode() if message else '?'}"


# --------------------------------------------------------------------------
# Model + per-connection stream
# --------------------------------------------------------------------------
class DiarModel:
    def __init__(self) -> None:
        if not MODEL_PATH:
            raise RuntimeError("DIAR_MODEL is not configured")
        self.lib = ctypes.CDLL(LIB)
        _bind(self.lib)
        cfg = DiarCfg()
        cfg.size = ctypes.sizeof(DiarCfg)
        cfg.model_path = MODEL_PATH.encode()
        cfg.gpu = GPU
        cfg.preset = PRESET.encode() if PRESET else None
        handle = c_void_p()
        status = self.lib.nemo_speech_diar_create(byref(cfg), byref(handle))
        if status:
            raise RuntimeError(f"diar_create: {_error(self.lib, status)}")
        self.handle = handle

    @property
    def num_speakers(self) -> int:
        return int(self.lib.nemo_speech_diar_num_speakers(self.handle))

    def open_stream(self) -> "DiarStream":
        handle = c_void_p()
        status = self.lib.nemo_speech_diar_stream_open(self.handle, byref(handle))
        if status:
            raise RuntimeError(f"diar_stream_open: {_error(self.lib, status)}")
        return DiarStream(self.lib, handle)


class DiarStream:
    def __init__(self, lib: ctypes.CDLL, handle: c_void_p) -> None:
        self.lib = lib
        self.handle = handle
        self.finished = False

    def push(self, samples: np.ndarray) -> None:
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        status = self.lib.nemo_speech_diar_stream_push_f32(
            self.handle,
            samples.ctypes.data_as(POINTER(c_float)),
            samples.size,
            SAMPLE_RATE,
        )
        if status:
            raise RuntimeError(f"diar_stream_push: {_error(self.lib, status)}")

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        status = self.lib.nemo_speech_diar_stream_finish(self.handle)
        if status:
            raise RuntimeError(f"diar_stream_finish: {_error(self.lib, status)}")

    def segments(self) -> list[dict]:
        count = c_size_t(0)
        status = self.lib.nemo_speech_diar_segments(
            self.handle, None, None, 0, byref(count)
        )
        if status:
            raise RuntimeError(f"diar_segments(count): {_error(self.lib, status)}")
        if count.value == 0:
            return []
        buf = (Seg * count.value)()
        status = self.lib.nemo_speech_diar_segments(
            self.handle, None, buf, count.value, byref(count)
        )
        if status:
            raise RuntimeError(f"diar_segments(fill): {_error(self.lib, status)}")
        return [
            {
                "start": round(buf[i].start_time, 3),
                "end": round(buf[i].end_time, 3),
                # The client normalises labels on first appearance; the number
                # itself only has to be stable within the stream.
                "speaker": f"speaker_{buf[i].speaker}",
            }
            for i in range(count.value)
        ]

    def close(self) -> None:
        if self.handle:
            self.lib.nemo_speech_diar_stream_close(self.handle)
            self.handle = c_void_p()


MODEL: DiarModel | None = None
COMPUTE_LOCK = asyncio.Lock()


async def _run(func, *args):
    async with COMPUTE_LOCK:
        return await asyncio.to_thread(func, *args)


# --------------------------------------------------------------------------
# WebSocket server
# --------------------------------------------------------------------------
class SegmentDiff:
    """Track what the client has seen and return only what changed.

    The SDK reports every segment of the stream on each call. While two people
    overlap, more than one segment grows at once, so re-sending only the last
    one would leave the other speaker's turn truncated on the client. Segments
    are keyed by (speaker, start): a new key or a longer end is re-sent.
    """

    def __init__(self) -> None:
        self._ends: dict[tuple[str, float], float] = {}

    def changed(self, segments: list[dict]) -> list[dict]:
        out = []
        for segment in segments:
            key = (segment["speaker"], segment["start"])
            if self._ends.get(key) != segment["end"]:
                self._ends[key] = segment["end"]
                out.append(segment)
        out.sort(key=lambda item: (item["start"], item["end"]))
        return out


def _update(segments: list[dict]) -> dict:
    return {
        "type": "diarization.update",
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "segments": segments,
    }


async def handler(connection: websockets.ServerConnection) -> None:
    try:
        stream = await asyncio.to_thread(MODEL.open_stream)
    except Exception as error:  # noqa: BLE001 - one bad session must not kill the server
        print(f"[diar-stream] open failed: {error}", flush=True)
        await connection.send(json.dumps({"type": "error", "message": str(error)}))
        return

    await connection.send(
        json.dumps(
            {
                "type": "session.ready",
                "sample_rate": SAMPLE_RATE,
                "format": "pcm16",
                "channels": 1,
                "max_audio_bytes": 32000,
            }
        )
    )
    processed_s = 0.0
    diff = SegmentDiff()
    print("[diar-stream] session started", flush=True)
    try:
        async for message in connection:
            if isinstance(message, (bytes, bytearray, memoryview)):
                pcm = np.frombuffer(bytes(message), dtype="<i2")
                if pcm.size == 0:
                    continue
                samples = pcm.astype(np.float32) / 32768.0
                try:
                    await _run(stream.push, samples)
                    segments = await _run(stream.segments)
                except Exception as error:  # noqa: BLE001 - report and stop this session
                    print(f"[diar-stream] push failed: {error}", flush=True)
                    await connection.send(
                        json.dumps({"type": "error", "message": str(error)})
                    )
                    break
                processed_s += samples.size / SAMPLE_RATE
                await connection.send(
                    json.dumps(
                        {"type": "audio.ack", "processed_until": round(processed_s, 3)}
                    )
                )
                changed = diff.changed(segments)
                if changed:
                    await connection.send(json.dumps(_update(changed)))
                continue

            try:
                event = json.loads(message)
            except (TypeError, ValueError):
                continue
            if event.get("type") != "audio.end":
                continue
            try:
                await _run(stream.finish)
                segments = await _run(stream.segments)
            except Exception as error:  # noqa: BLE001
                print(f"[diar-stream] finish failed: {error}", flush=True)
                await connection.send(
                    json.dumps({"type": "error", "message": str(error)})
                )
                break
            # Only segments that changed since the last update are sent;
            # resending everything makes the client append duplicate turns.
            tail = diff.changed(segments)
            if tail:
                await connection.send(json.dumps(_update(tail)))
            await connection.send(
                json.dumps(
                    {"type": "diarization.done", "duration": round(processed_s, 3)}
                )
            )
            print(
                f"[diar-stream] session done {processed_s:.1f}s "
                f"segments={len(segments)}",
                flush=True,
            )
            break
    finally:
        await asyncio.to_thread(stream.close)


async def process_request(connection, request):
    path = request.path.split("?", 1)[0]
    if path == "/health":
        payload = json.dumps(
            {
                "status": "ok",
                "model": MODEL_PATH,
                "preset": PRESET,
                "speakers": MODEL.num_speakers if MODEL else 0,
            }
        )
        return connection.respond(HTTPStatus.OK, payload)
    if path != PATH:
        return connection.respond(HTTPStatus.NOT_FOUND, "not found")
    return None


async def main() -> None:
    global MODEL
    MODEL = await asyncio.to_thread(DiarModel)
    print(
        f"[diar-stream] model={MODEL_PATH} preset={PRESET} "
        f"gpu={GPU} speakers={MODEL.num_speakers}",
        flush=True,
    )
    async with websockets.serve(
        handler,
        "0.0.0.0",
        PORT,
        process_request=process_request,
        max_size=8 * 1024 * 1024,
        ping_interval=20,
        ping_timeout=20,
    ):
        print(f"[diar-stream] listening on 0.0.0.0:{PORT}{PATH}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
