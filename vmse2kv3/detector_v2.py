#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import logging
import queue
import socket
import threading
import time

import numpy as np
import sounddevice as sd

from core import SAMPLE_RATE, Detector


class SwearWordDetector:

    def __init__(
        self,
        model='tiny',
        input_device: int = None,
        queue_threshold: int = 16,
        block_duration: int = 30,
        swear_words: list[str] | None = None,
        firmware_address: tuple[str, int] | None = None,
        phoneme_invocation_threshold = 0.5,
        phoneme_correction_threshold = 1.0,
        temperature=0.0,
        **model_params,
    ):

        """
        :param model: whisper.cpp model name or a direct path to a`ggml` model
        :param input_device: The input device (aka microphone), keep it None to take the default
        :param queue_threshold: The inference won't be running until the data queue is having at least `queue_threshold` elements
        :param block_duration: minimum time audio updates in ms
        :param model_params: any other parameter to pass to the whsiper.cpp model see ::: pywhispercpp.constants.PARAMS_SCHEMA
        """

        self.input_device = input_device
        self.sample_rate = SAMPLE_RATE  # same as whisper.cpp
        self.channels = 1  # same as whisper.cpp
        self.block_duration = block_duration
        self.block_size = int(self.sample_rate * self.block_duration / 1000)
        self.q = queue.Queue()
        self.transcribe_queue = queue.Queue()

        self.queue_threshold = queue_threshold
        self.firmware_address = firmware_address

        self.detector = Detector(
            model,
            swear_words=swear_words,
            phoneme_invocation_threshold=phoneme_invocation_threshold,
            phoneme_correction_threshold=phoneme_correction_threshold,
            temperature=temperature,
            **model_params,
        )

    def _audio_callback(self, indata, frames, time, status):
        # Ideally called from sounddevice InputStream thread
        if status:
            logging.warning(F"underlying audio stack warning:{status}")

        assert frames == self.block_size

        self.q.put(indata.copy())

        if self.q.qsize() > self.queue_threshold:
            audio_data = np.array([])
            while self.q.qsize() > 0:
                audio_data = np.append(audio_data, self.q.get())
            self.transcribe_queue.put(audio_data.copy())

    def _transcribe_speech(self, audio_data):
        a = time.time()
        detections, _transcript = self.detector.detect(audio_data)
        b = time.time()
        print("transcribe time:", b-a, "record time:", len(audio_data) / 16000)

        for detection in detections:
            print("!" * 30, f"swear word '{detection.word}' detected (p={detection.p})")
            if self.firmware_address:
                self.send_word(detection.word)

    def send_word(self, word):
        word = bytes(word, 'utf-8')

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(word, self.firmware_address)

    def transcription_process(self, *args, **kwargs):
        while True:
            audio_data = self.transcribe_queue.get()

            print('transcribing')
            self._transcribe_speech(np.array(audio_data))
            print('end of transcribing')

    def start(self) -> None:
        t = threading.Thread(target=self.transcription_process)
        t.start()

        with sd.InputStream(
                device=self.input_device,  # the default input device
                channels=self.channels,
                samplerate=SAMPLE_RATE,
                blocksize=self.block_size,
                callback=self._audio_callback):

            try:
                logging.info(f"Listening ... (CTRL+C to stop)")
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                logging.info("Stopping")

    @staticmethod
    def available_devices():
        return sd.query_devices()


def _main():
    parser = argparse.ArgumentParser(description="", allow_abbrev=True)
    parser.add_argument('-m', '--model', default='tiny.en', type=str, help="Whisper.cpp model, default to %(default)s")
    parser.add_argument('-ind', '--input_device', type=str, default=None,
                        help=f'Id/name of The input device (aka microphone)\n'
                             f'available devices {SwearWordDetector.available_devices()}')
    parser.add_argument('-bd', '--block_duration', default=150, type=int,
                        help=f"minimum time audio updates in ms, default to %(default)s")
    parser.add_argument('-qt', '--queue_threshold', default=16, type=int,
                        help="number of items in the audio queue before transcribing. default %(default)s")
    parser.add_argument('-actx', '--audio_context', default=1500, type=int,
                        help=(
                            "Audio context window size. Lower is faster. Note for OpenVINO: Must be supported "
                            "by the model. Use the custom OpenVINO conversion script in ./scripts/ to build "
                            "a model that supports lower audio contexts."),
    )
    parser.add_argument('--list-devices', action='store_true',
        help="List available capture devices and their indices and exit.",
    )
    parser.add_argument('--phoneme-correction-threshold', type=float, default=1.0,
        help=(
            'Threshold to reach to cause a token to be corrected with a swear '
            'word. The score that is compared against this threshold is a '
            'weighted combination of the levensthein distance on the output '
            'of different phoneme translation algorithms, so the higher the '
            'score, the higher the dissimilarity.'
        ),
    )
    parser.add_argument('--phoneme-invocation-threshold', type=float, default=0.5,
        help=(
            'Threshold for the word probability to invoke the phoneme '
            'error correction (i.e. finding a swear word that sounds similar). '
            'This threshold is compared against the conditional probability of '
            'the word\'s tokens as detected by whisper.'
        ),
    )
    parser.add_argument('--host', type=str, default='0.0.0.0',
        help='address to send detected words to',
    )
    parser.add_argument('--port', type=int, default=1800,
        help='port to send detected words to',
    )
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('word_list', type=argparse.FileType('r'),
        help="Path to the newline-separated list of swear words to be detected.",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.list_devices:
        for dev in sd.query_devices():
            print(dev)
        return

    swear_words = [n.strip() for n in args.word_list]

    detector = SwearWordDetector(
        model=args.model,
        input_device=args.input_device,
        block_duration=args.block_duration,
        queue_threshold=args.queue_threshold,
        language="de",
        swear_words=swear_words,
        firmware_address=(args.host, args.port),
        phoneme_invocation_threshold=args.phoneme_invocation_threshold,
        phoneme_correction_threshold=args.phoneme_correction_threshold,
        audio_ctx=args.audio_context,
        temperature=args.temperature,
        #greedy={'best_of': 5},
        #params_sampling_strategy=0, # 0 = greedy, 1 = beam search
    )
    detector.start()


if __name__ == '__main__':
    _main()
