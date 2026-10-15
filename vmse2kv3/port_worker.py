#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Detector worker for VMSEaaS, run as an Erlang port.

Loads the model once, then answers requests on stdin until stdin closes.
Every message in both directions is a 4-byte big-endian length followed by the
payload (Erlang's `{:packet, 4}`):

- request: 4-byte big-endian request id, then A-law 8 kHz mono audio
- reply: JSON `{"id": 1, "detections": [{"word": "...", "p": 0.9}],
  "transcript": "...", "ms": 700}`, or `{"id": 1, "error": "..."}`
- once at start-up, after loading the model: `{"ready": true}`

stdout carries nothing but these messages: everything else (whisper.cpp and
Python logging) goes to stderr.
"""

import argparse
import json
import logging
import os
import struct
import sys
import time

from telephony import alaw_8k_to_float_16k


log = logging.getLogger("port_worker")


def protocol_stream():
    """Takes over stdout for the protocol and points file descriptor 1 at
    stderr, so stray output from C libraries cannot corrupt the stream."""
    out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return out


def read_exact(stream, n: int) -> bytes | None:
    data = b''
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


def read_message(stream) -> bytes | None:
    header = read_exact(stream, 4)
    if header is None:
        return None
    (length,) = struct.unpack('>I', header)
    return read_exact(stream, length)


def write_message(stream, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    stream.write(struct.pack('>I', len(data)) + data)


def handle(detector, message: bytes) -> dict:
    if len(message) < 4:
        return {"id": None, "error": "request too short"}

    (request_id,) = struct.unpack('>I', message[:4])
    try:
        start = time.monotonic()
        detections, transcript = detector.detect(alaw_8k_to_float_16k(message[4:]))
        return {
            "id": request_id,
            "detections": [{"word": d.word, "p": d.p} for d in detections],
            "transcript": transcript,
            "ms": round((time.monotonic() - start) * 1000),
        }
    except Exception as e:  # keep serving other requests
        log.exception("detection failed")
        return {"id": request_id, "error": repr(e)}


def _main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('-m', '--model', required=True, help="Path to the ggml model")
    parser.add_argument('-actx', '--audio_context', default=768, type=int)
    parser.add_argument('-l', '--language', default='de')
    parser.add_argument('--phoneme-invocation-threshold', type=float, default=0.5)
    parser.add_argument('--phoneme-correction-threshold', type=float, default=1.0)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('-v', '--verbose', action='store_true', help="Log every token")
    parser.add_argument('word_list', type=argparse.FileType('r'),
                        help="Path to the newline-separated list of swear words.")
    args = parser.parse_args()

    out = protocol_stream()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stderr,
        format="[detector] %(message)s",
    )

    # Imported late: loading the model stack is slow and may print.
    from core import Detector

    swear_words = [line.strip() for line in args.word_list if line.strip()]
    detector = Detector(
        model=args.model,
        swear_words=swear_words,
        language=args.language,
        audio_ctx=args.audio_context,
        phoneme_invocation_threshold=args.phoneme_invocation_threshold,
        phoneme_correction_threshold=args.phoneme_correction_threshold,
        temperature=args.temperature,
    )
    log.info("ready: %d words, model %s", len(swear_words), args.model)
    write_message(out, {"ready": True})

    stdin = sys.stdin.buffer
    while (message := read_message(stdin)) is not None:
        write_message(out, handle(detector, message))

    # stdin closed: we are done. Skip interpreter teardown, which crashes
    # (SIGSEGV) while freeing the whisper.cpp context and its callback.
    log.info("stdin closed, exiting")
    out.close()
    os._exit(0)


if __name__ == '__main__':
    _main()
