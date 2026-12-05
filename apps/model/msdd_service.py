#!/usr/bin/env python3
"""NeMo MSDD diarization microservice (HTTP).

POST /diarize
  body: raw little-endian float32 mono samples at X-Sample-Rate (16000)
  headers: X-Num-Speakers (optional), X-Max-Speakers (optional)
  -> {"segments": [{"start","end","speaker"}], "speakers": N, "elapsed_s": x}

GET /health -> {"status": "ok", "loaded": bool, "model": ...}

The NeMo model is loaded lazily on the first request and unloaded again after
MSDD_IDLE_UNLOAD_SECONDS so it does not hold VRAM while meetings are running.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MODEL = os.environ.get("MSDD_MODEL", "diar_msdd_telephonic")
VAD_MODEL = os.environ.get("MSDD_VAD_MODEL", "vad_multilingual_marblenet")
DEVICE = os.environ.get("MSDD_DEVICE", "cuda")
IDLE_UNLOAD = float(os.environ.get("MSDD_IDLE_UNLOAD_SECONDS", "300"))
MAX_BODY = 512 * 1024 * 1024

LOCK = threading.Lock()
DIARIZER = None
LAST_USED = 0.0


def _unload():
    global DIARIZER
    if DIARIZER is None:
        return
    DIARIZER = None
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    print("[msdd-svc] model unloaded", flush=True)


def _idle_watcher():
    while True:
        time.sleep(30)
        with LOCK:
            if DIARIZER is not None and time.time() - LAST_USED > IDLE_UNLOAD:
                _unload()


def _ensure_model():
    global DIARIZER
    if DIARIZER is not None:
        return DIARIZER
    from nemo.collections.asr.models.msdd_models import NeuralDiarizer

    print(f"[msdd-svc] loading {MODEL} ({DEVICE})", flush=True)
    started = time.time()
    DIARIZER = NeuralDiarizer.from_pretrained(
        MODEL, vad_model_name=VAD_MODEL, map_location=DEVICE
    )
    print(f"[msdd-svc] loaded in {time.time() - started:.1f}s", flush=True)
    return DIARIZER


def _diarize(samples: np.ndarray, sample_rate: int, num_speakers):
    global LAST_USED
    if sample_rate != 16000:
        raise ValueError("MSDD service expects 16 kHz audio")
    diarizer = _ensure_model()
    with tempfile.TemporaryDirectory(prefix="msdd-") as workdir:
        wav_path = os.path.join(workdir, "audio.wav")
        clipped = np.clip(np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        with wave.open(wav_path, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes((clipped * 32767).astype("<i2").tobytes())
        max_speakers = max(1, int(num_speakers or 20))
        annotation = diarizer(
            wav_path,
            num_speakers=num_speakers,
            max_speakers=max_speakers,
            out_dir=workdir,
            verbose=False,
        )
        if annotation is None:
            raise RuntimeError("MSDD returned no annotation")
        labels = sorted({label for _, _, label in annotation.itertracks(yield_label=True)})
        identity = {label: index + 1 for index, label in enumerate(labels)}
        segments = []
        for turn, _, label in annotation.itertracks(yield_label=True):
            start = float(turn.start)
            end = float(turn.end)
            if end <= start:
                continue
            segments.append({"start": round(start, 3), "end": round(end, 3),
                             "speaker": identity[label]})
    LAST_USED = time.time()
    segments.sort(key=lambda item: (item["start"], item["end"]))
    return segments, len(identity)


class Handler(BaseHTTPRequestHandler):
    server_version = "meetily-msdd/1.0"

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        if self.path.split("?", 1)[0] == "/health":
            with LOCK:
                loaded = DIARIZER is not None
            self._json(200, {"status": "ok", "loaded": loaded, "model": MODEL})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        if self.path.split("?", 1)[0] != "/diarize":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "invalid content length"})
            return
        try:
            sample_rate = int(self.headers.get("X-Sample-Rate", "16000"))
        except ValueError:
            sample_rate = 16000
        num_speakers = None
        raw_speakers = self.headers.get("X-Num-Speakers")
        if raw_speakers:
            try:
                num_speakers = max(1, int(raw_speakers))
            except ValueError:
                num_speakers = None
        raw = self.rfile.read(length)
        if len(raw) % 4:
            self._json(400, {"error": "body must be float32 samples"})
            return
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if samples.size < int(0.5 * sample_rate):
            self._json(400, {"error": "audio too short"})
            return
        started = time.time()
        try:
            with LOCK:
                segments, speakers = _diarize(samples, sample_rate, num_speakers)
        except Exception as error:  # noqa: BLE001 - report and keep serving
            self._json(500, {"error": str(error)[:500]})
            return
        self._json(200, {"segments": segments, "speakers": speakers,
                         "elapsed_s": round(time.time() - started, 1)})

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("[msdd-svc] " + fmt % args + "\n")


def main() -> int:
    host = os.environ.get("MSDD_HOST", "0.0.0.0")
    port = int(os.environ.get("MSDD_PORT", "8080"))
    threading.Thread(target=_idle_watcher, daemon=True).start()
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"[msdd-svc] listening on {host}:{port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
