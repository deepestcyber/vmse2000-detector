#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import logging
import queue
import re
import string
import socket
import threading
import time
from typing import Callable
from functools import partial

import numpy as np
import sounddevice as sd
import pywhispercpp.constants as constants
import _pywhispercpp as pw
from pywhispercpp.model import ParakeetModel
from termcolor import colored

from g2p_de import G2p
from phonsim import sequence_distance


# characters that are considered whitespace. Note that for parakeet
# the '▁' character is used in the beginning of tokens instead of whitespace
# (whisper). All whitespace want to be stripped from tokens before
# classification as swear word.
WHITESPACE = '▁' + string.whitespace + string.punctuation

# Graphene to phoneme converter.
g2p = G2p()

# list of words that are often times confused with very similarly sounding
# words and should be considered for phoneme correction. we use this list
# as a pre-filter to keep the false-positives from phoneme correction at bay.
#
# Each word is assigned a custom threshold at which a correction is applied.
WORDS_TO_CORRECT = {

}

# we use a logger here to make it easier to redirect outputs to other streams
# which is useful if the detector is used in IPC scenarios using stdin/stdout.
log = logging.getLogger(__name__)


def token_to_str(ctx, tid: int) -> str:
    # this exists since the given ctx.token_to_str cannot deal with
    # all unicode characters apparently :)
    #return str(pw.whisper_token_to_bytes(ctx, tid), 'utf8', 'ignore')
    return str(pw.parakeet_token_to_bytes(ctx, tid), 'utf8', 'ignore')


def colored_token(token_str, token_prob):
    colors = ['red', 'light_red', 'yellow', 'light_yellow', 'green']
    idx = int(token_prob / (1/len(colors)))

    if idx >= len(colors):
        idx = len(colors) - 1

    return colored(token_str, colors[idx])


def compare_phonemes_phonesim(word1, word2):
    """Levenshtein distance between phoneme representations of word1 and 2.
    Swaps are weighted using a phoneme similarity score. The total score
    is weighted by the length of the phoneme representation of word2, assuming
    that it is the reference word.

    We normalize to len(phonemes(word2)) to stabilize when using threshold
    values (if we normalize to max/min(len(word1), len(word2)) the score
    is influenced by the longest/shortest word but to get a good threshold
    we should only normalize wrt. the reference).

    For debugability we return the score along with a trace of steps that
    were taken along the way (to debug after detection).
    """
    code1 = g2p(word1)
    code2 = g2p(word2)

    return sequence_distance(code1, code2) / len(code2), [
        f"{code1} vs. {code2}"
    ]


def compare_phonemes_g2p_cosine(word1, word2):
    """Cosine distance between g2p_de grapheme embeddings. The smaller
    the value, the closer the two words are phonetically.

    Comparison methods are used to return a trace for debuability but
    in this case there is currently no useful intermediate information,
    which is why the trace is always [].
    """
    def get_hidden(word):
        enc = g2p.encode(word)
        enc = g2p.gru(enc, len(word) + 1, g2p.enc_w_ih, g2p.enc_w_hh,
                       g2p.enc_b_ih, g2p.enc_b_hh, h0=np.zeros((1, g2p.enc_w_hh.shape[-1]), np.float32))
        return enc[:, -1, :]

    h1 = get_hidden(word1) / len(word1)
    h2 = get_hidden(word2) / len(word2)

    m1 = np.sqrt((h1 ** 2).sum())
    m2 = np.sqrt((h2 ** 2).sum())

    return 1 - ((h1 * h2).sum() / (m1 * m2)), []


def merge_tokens(merge_token):
    token = ''.join(merge_token[0])
    p = np.mean(merge_token[1])
    return token, p


def merged_tokens_from_prediction(num_tokens, ctx, state, segment):
    """gets merged tokens (i.e. tokens that are word parts) with their
    combined probability.
    """
    merged_tokens = []
    merge_token = None

    for token_idx in range(num_tokens):
        if not state:
            #token_data = pw.whisper_full_get_token_data(ctx, segment, token_idx)
            token_data = pw.parakeet_full_get_token_data(ctx, segment, token_idx)
        else:
            token_data = pw.parakeet_full_get_token_data_from_state(state, segment, token_idx)

        token = token_to_str(ctx, token_data.id)

        log.debug("token: " + colored_token("'"+token+"'", token_data.p))

        # we attempt to merge tokens that are likely to be part of a
        # larger word. the vocabulary seems to be ordered in such a way
        # that tokens may start with a whitespace but don't end with one.
        # this way we can just see if the next token starts with a
        # punctuation token in which case we stop merging.

        if merge_token is None:
            merge_token = ([token], [token_data.p])
            continue

        # this token is mergeable, collect it for merging
        if not token or token[0] not in WHITESPACE:
            merge_token[0].append(token)
            merge_token[1].append(token_data.p)
            continue

        # this token is not mergeable so
        # - merging of the previous token is done
        # - merging of possible future tokens begins now
        merged_tokens.append(merge_tokens(merge_token))
        merge_token = ([token], [token_data.p])

    # collect leftover merge tokens so they get processed as well.
    if merge_token:
        merged_tokens.append(merge_tokens(merge_token))

    return merged_tokens


def apply_phonetic_corrections(merged_tokens, phoneme_invocation_threshold, phoneme_correction_threshold):
    # check individual tokens for phonetic similarity with swear
    # words if their probability is low.
    merged_tokens = list(merged_tokens)

    for token, proba in merged_tokens:
        if proba >= phoneme_invocation_threshold:
            continue

        if proba <= 0.15:
            continue

        token = token.lower().strip(WHITESPACE)
        if not token.isalpha():
            continue

        found_match = False

        for swear_word, threshold in WORDS_TO_CORRECT.items():
            # exclude the case of self-similarity to not double report
            if token == swear_word:
                continue

            score, trace = compare_phonemes_phonesim(token, swear_word)
            if score < threshold:
                log.debug(f"{token} (p={proba}) => {swear_word} because of phonemes! ({score})")
                log.debug(trace)
                merged_tokens.append((swear_word, 1 - score))
                found_match = True
                break

        if found_match:
            break
    return merged_tokens


class SwearWordDetectorTranscriber:
    """Created by SwearWordDetector.get_transcriber().

    This is useful if you want to share one model between several threads
    while doing inference in parallel. Each transcriber has its own state
    and accesses the shared model only by reading.

    Only tested with the parakeet API, whisper likely needs some changes.
    """
    def __init__(
        self,
        detector,
    ):
        self._detector = detector
        self._state = pw.parakeet_init_state(self._detector.pwcpp_model._ctx)
        self._params = self._detector.pwcpp_model._create_params(0)
        self.window = []

        sample_rate = detector.pwcpp_model.MODEL_SAMPLE_RATE
        self.keep_s = 0.2 * sample_rate
        self.chunk_length = 0.15 * sample_rate
        self.chunk_limit = (3 * sample_rate)
        self.window_len = 0

    def transcribe(self, audio_chunk):
        assert len(audio_chunk) <= self.chunk_length

        self.window.append(audio_chunk)
        self.window_len += len(audio_chunk)

        if self.window_len < self.chunk_limit:
            return None

        audio = np.concatenate(self.window)

        state = self._state
        ctx = self._detector.pwcpp_model._ctx
        ret = pw.parakeet_full_with_state(
            ctx, state, self._params, audio, audio.size,
        )

        if ret != 0:
            raise RuntimeError(ret)

        num_tokens = pw.parakeet_full_n_tokens_from_state(state, 0)
        merged_tokens = merged_tokens_from_prediction(
            num_tokens,
            ctx,
            state,
            0,
        )

        keep = 5
        self.window_len -= sum(len(n) for n in self.window[:-keep])
        self.window = self.window[-keep:]

        return merged_tokens

    def detect(self, audio_chunk):
        merged_tokens = self.transcribe(audio_chunk)

        if merged_tokens is None:
            return []

        log_string = ""
        for token, p in merged_tokens:
            log_string += f"'{colored_token(token, p)}'"
        log.info(log_string)

        swear_words = self._detector.swear_words
        candidates = []
        for token, p in merged_tokens:
            word = token.lower().strip(WHITESPACE)
            if word in swear_words:
                log.info("!" * 30 + f" swear word '{word}' detected (p={p})")
                candidates.append((word, p))
        return candidates

    def __del__(self):
        pw.parakeet_free_state(self._state)


class SwearWordDetector:

    def __init__(
        self,
        model='tiny',
        input_device: int = None,
        queue_threshold: int = 16,
        block_duration: int = 30,
        swear_words: list[str] | None = None,
        firmware_address: tuple[str, int] | None = None,
        phoneme_invocation_threshold=0.5,
        phoneme_correction_threshold=1.0,
        minimum_token_probability=0.4,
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

        if not swear_words:
            raise ValueError("Need swear words for detection.")

        self.swear_words = swear_words
        self.queue_threshold = queue_threshold
        self.firmware_address = firmware_address
        self.phoneme_invocation_threshold = phoneme_invocation_threshold
        self.phoneme_correction_threshold = phoneme_correction_threshold
        self.minimum_token_probability = minimum_token_probability

        self.pwcpp_model = ParakeetModel(
            model,
            # disabling context was found to be good for whisper and parakeet alike.
            # with parakeet the model would predict almost nothing well and predicted
            # '.' on white noise instead of nothing.
            # (this is the default anyway, just here for documentation)
            no_context=True,
            **model_params,
        )

        self.input_device = input_device
        self.sample_rate = self.pwcpp_model.MODEL_SAMPLE_RATE
        self.channels = 1
        self.block_duration = block_duration
        self.block_size = int(self.sample_rate * self.block_duration / 1000)

        self.q = queue.Queue()
        self.transcribe_queue = queue.Queue()


        # Since we want token probabilities (non-averaged) it is more efficient
        # to implement the new segment handler ourselves.
        #pw.assign_new_segment_callback(
        #    self.pwcpp_model._params,
        #    partial(self.on_new_segment, instance=self),
        #)
        pw.assign_parakeet_new_segment_callback(
            self.pwcpp_model._params,
            partial(self.on_new_segment, instance=self)
        )

    def get_transcriber(self):
        """Gets a thread safe transcriber instance that can be used to share
        a model between several threads.

        Note that this forbids the use of the SwearWordDetector's own
        processing (e.g. using `.start()`).
        """
        return SwearWordDetectorTranscriber(self)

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
            # put some back into the input queue to smooth the edges.
            # more than one block at 150ms / block was found to be too much
            # as it risks double detections.
            self.q.put(audio_data[-self.block_size:].copy())

    def _transcribe_speech(self, audio_data):
        # Appending zeros to the audio data as a workaround for short audio packets
        #audio_data = np.concatenate([audio_data, np.zeros((int(self.sample_rate) + 10))])

        # running the inference, will call the new segment callback
        # (self.on_new_segment) when new segments are detected.
        a = time.perf_counter()
        self.pwcpp_model.transcribe(audio_data)
        b = time.perf_counter()
        sr = self.pwcpp_model.MODEL_SAMPLE_RATE
        log.info(f"transcribe time: {b-a} record time: {len(audio_data) / sr}")

    def send_word(self, word):
        word = bytes(word, 'utf-8')

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(word, self.firmware_address)

    def process_merged_tokens(self, detected_words: list[tuple[str, float]]):
        log_string = ""
        for token, p in detected_words:
            log_string += f"'{colored_token(token, p)}'"
        log.info(log_string)

        for token, p in detected_words:
            word = token.lower().strip(WHITESPACE)
            if word in self.swear_words:
                if p < self.minimum_token_probability:
                   log.debug(f"rejected {word} due to low probability ({p}).")
                   continue
                log.info("!" * 30 + f" swear word '{word}' detected (p={p})")
                if self.firmware_address:
                    self.send_word(word)

    def new_segment_callback(self, ctx, n_new):
        n_segments = self.pwcpp_model._seg_n_segments(ctx)
        start = n_segments - n_new

        if not n_segments:
            return

        # collected tokens over all segments
        merged_tokens = []

        # decoder segments contain a bunch of tokens
        for segment in range(start, n_segments):
            #num_tokens = pw.whisper_full_n_tokens(ctx, segment)
            num_tokens = self.pwcpp_model._seg_n_tokens(ctx, segment)
            merged_tokens = merged_tokens_from_prediction(num_tokens, ctx, None, segment)

            merged_tokens = apply_phonetic_corrections(
                merged_tokens,
                self.phoneme_invocation_threshold,
                self.phoneme_correction_threshold,
            )

            # final processing of tokens
            self.process_merged_tokens(merged_tokens)

    def transcription_process(self, *args, **kwargs):
        while True:
            audio_data = self.transcribe_queue.get()

            log.info('transcribing')
            self._transcribe_speech(np.array(audio_data))
            log.info('end of transcribing')

    @staticmethod
    def on_new_segment(ctx, n_new, user_data, instance) -> None:
        instance.new_segment_callback(ctx, n_new)

    def start(self) -> None:
        if False:
            data = Model._load_audio('/home/pi/code/whisper.cpp/samples/jfk.wav')

            for i in range(0, len(data), self.block_size):
                frame = data[i:i+self.block_size]
                self._audio_callback(frame, self.block_size, 0, 0)


            return

        t = threading.Thread(target=self.transcription_process)
        t.start()

        with sd.InputStream(
                device=self.input_device,  # the default input device
                channels=self.channels,
                samplerate=self.pwcpp_model.MODEL_SAMPLE_RATE,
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
    parser.add_argument('-qt', '--queue_threshold', default=20, type=int,
                        help="number of items in the audio queue before transcribing. default %(default)s")
    parser.add_argument('-actx', '--audio_context', default=None, type=int,
                        help=(
                            "Audio context window size. Lower is faster. Note for OpenVINO: Must be supported "
                            "by the model. Use the custom OpenVINO conversion script in ./scripts/ to build "
                            "a model that supports lower audio contexts."),
    )
    parser.add_argument("--debug", action="store_true", help="Turn on debug logging.")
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
    parser.add_argument('--minimum-token-probability', '-mp', type=float, default=0.5,
        help=(
            'The minimum token probability for the swear word token to be '
            'recognized as a swear word. This is usually a trade-off between '
            'accuracy and coverage: a lower probability threshold increases '
            'the chance for false-positives but increases the chance to match '
            'in uncertain / noisy situations.'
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

    if args.debug:
        log.setLevel(logging.DEBUG)

    if args.list_devices:
        for dev in sd.query_devices():
            log.info(dev)
        return

    if args.audio_context is None:
        # parakeet models have a dynamic context window and support streaming
        # by default and therefore do not need a minimum audio context window.
        # whisper OTOH is uses a fixed window and 1500ms is a good trade-off
        # between runtime and detection performance.
        if 'parakeet' in args.model.lower():
            args.audio_context = 0
        else:
            args.audio_context = 1500

    swear_words = [n.strip() for n in args.word_list]

    detector = SwearWordDetector(
        model=args.model,
        input_device=args.input_device,
        block_duration=args.block_duration,
        queue_threshold=args.queue_threshold,
        #language="de",  # whisper-specific
        swear_words=swear_words,
        firmware_address=(args.host, args.port),
        phoneme_invocation_threshold=args.phoneme_invocation_threshold,
        phoneme_correction_threshold=args.phoneme_correction_threshold,
        minimum_token_probability=args.minimum_token_probability,
        audio_ctx=args.audio_context,
        temperature=args.temperature,
        #greedy={'best_of': 5},
        #params_sampling_strategy=0, # 0 = greedy, 1 = beam search
    )

    """
    t = detector.get_transcriber()

    data = detector.pwcpp_model._load_audio('./data/nutteschlampekacksheisse_16k.wav')
    block_size = 150
    for i in range(0, len(data), block_size):
        frame = data[i:i+block_size]
        #t.transcribe(frame)
        detected = t.detect(frame)
        if detected:
            print(detected)

    return
    """

    detector.start()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    _main()
