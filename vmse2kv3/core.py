#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Swear word detection on audio chunks, independent of where the audio comes
from (microphone, telephone, file).

`Detector.detect` takes 16 kHz mono float audio, transcribes it with
whisper.cpp and returns the swear words found, including words corrected by
phoneme similarity. This is the logic of `detector_v2.py`, unchanged, moved
out of the microphone capture so other front ends (e.g. `port_worker.py`)
can use it.
"""

import logging
import string
from dataclasses import dataclass
from functools import partial

import numpy as np
import pywhispercpp.constants as constants
import _pywhispercpp as pw
from pywhispercpp.model import Model

from g2p_de import G2p
from phonsim import sequence_distance


log = logging.getLogger(__name__)

SAMPLE_RATE = constants.WHISPER_SAMPLE_RATE

# Graphene to phoneme converter.
g2p = G2p()

# list of words that are often times confused with very similarly sounding
# words and should be considered for phoneme correction. we use this list
# as a pre-filter to keep the false-positives from phoneme correction at bay.
#
# Each word is assigned a custom threshold at which a correction is applied.
WORDS_TO_CORRECT = {
    "nutte": 0.20,
    "cyber": 0.13,
    "kackbratze": 0.20,
    "hackfresse": 0.30,
    "fotze": 0.15,
    "arschgeige": 0.43,
    "arschgesicht": 0.42,
    "ass": 0.02,
    "bimbo": 0.26,
    "bonze": 0.18,
    "asshole": 0.32,
    "crypto": 0.20,
    "bitcoin": 0.36,
}


@dataclass
class Detection:
    word: str
    p: float


def token_to_str(ctx, tid: int) -> str:
    # this exists since the given ctx.token_to_str cannot deal with
    # all unicode characters apparently :)
    return str(pw.whisper_token_to_bytes(ctx, tid), 'utf8', 'ignore')


def compare_phonemes(word1, word2):
    """Assumes word2 is the reference word."""
    code1 = g2p(word1)
    code2 = g2p(word2)

    return sequence_distance(code1, code2) / len(code2), [
        f"{code1} vs. {code2}"
    ]


def is_control_token(token: str) -> bool:
    """Whisper's special tokens such as [_BEG_], [_TT_100] or [_EOT_]."""
    return token.strip().startswith('[_')


def merge_segment_tokens(ctx, segment):
    """Merges the tokens of a decoder segment into words with their mean
    token probability."""
    num_tokens = pw.whisper_full_n_tokens(ctx, segment)

    def merge_tokens(merge_token):
        token = ''.join(merge_token[0])
        p = np.mean(merge_token[1])
        return token, p

    merged_tokens = []
    merge_token = None

    for token_idx in range(num_tokens):
        token_data = pw.whisper_full_get_token_data(ctx, segment, token_idx)
        token = token_to_str(ctx, token_data.id)

        log.debug("token %r p=%.2f", token, token_data.p)

        # we attempt to merge tokens that are likely to be part of a
        # larger word. the vocabulary seems to be ordered in such a way
        # that tokens may start with a whitespace but don't end with one.
        # this way we can just see if the next token starts with a
        # punctuation token in which case we stop merging.

        if merge_token is None:
            merge_token = ([token], [token_data.p])
            continue

        # this token is mergeable, collect it for merging
        if not token or token[0] not in string.whitespace + string.punctuation:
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


class Detector:

    def __init__(
        self,
        model='tiny',
        swear_words: list[str] | None = None,
        phoneme_invocation_threshold=0.5,
        phoneme_correction_threshold=1.0,
        temperature=0.0,
        **model_params,
    ):
        """
        :param model: whisper.cpp model name or a direct path to a`ggml` model
        :param swear_words: the words to detect
        :param model_params: any other parameter to pass to the whsiper.cpp model see ::: pywhispercpp.constants.PARAMS_SCHEMA
        """
        if not swear_words:
            raise ValueError("Need swear words for detection.")

        self.swear_words = swear_words
        self.phoneme_invocation_threshold = phoneme_invocation_threshold
        self.phoneme_correction_threshold = phoneme_correction_threshold

        # words found by the segment callback during the current detect()
        self._detections: list[Detection] = []
        self._transcript: list[str] = []

        self.pwccp_model = Model(
            model,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
            single_segment=True,
            no_context=True,
            temperature=temperature,
            **model_params,
        )

        # Since we want token probabilities (non-averaged) it is more efficient
        # to implement the new segment handler ourselves.
        pw.assign_new_segment_callback(
            self.pwccp_model._params,
            partial(self.on_new_segment, instance=self),
        )

    def detect(self, audio_data: np.ndarray) -> tuple[list[Detection], str]:
        """Transcribes 16 kHz mono float audio. Returns the detected swear
        words and the transcript."""
        self._detections = []
        self._transcript = []

        # running the inference, will call the new segment callback
        # (self.on_new_segment) when new segments are detected.
        self.pwccp_model.transcribe(audio_data)

        return self._detections, ''.join(self._transcript).strip()

    def process_merged_tokens(self, detected_words: list[tuple[str, float]]):
        log.info("words: %s", ' '.join(f"{token.strip()}({p:.2f})" for token, p in detected_words))

        for token, p in detected_words:
            word = token.lower().strip(string.punctuation + string.whitespace)
            if word in self.swear_words:
                log.info("swear word '%s' detected (p=%s)", word, p)
                self._detections.append(Detection(word, float(p)))

    def new_segment_callback(self, ctx, n_new):
        n_segments = pw.whisper_full_n_segments(ctx)
        start = n_segments - n_new

        if not n_segments:
            return

        # collected tokens over all segments
        merged_tokens = []

        # decoder segments contain a bunch of tokens
        for segment in range(start, n_segments):
            segment_tokens = merge_segment_tokens(ctx, segment)
            merged_tokens.extend(segment_tokens)
            self._transcript.extend(
                token for token, _p in segment_tokens if not is_control_token(token)
            )

            # check individual tokens for phonetic similarity with swear
            # words if their probability is low.
            for token, proba in merged_tokens:
                if proba >= self.phoneme_invocation_threshold:
                    continue

                if proba <= 0.15:
                    continue

                token = token.lower().strip()
                if not token.isalpha():
                    continue

                found_match = False

                for swear_word, threshold in WORDS_TO_CORRECT.items():
                    # exclude the case of self-similarity to not double report
                    if token.strip().lower() == swear_word:
                        continue

                    score, trace = compare_phonemes(token, swear_word)
                    if score < threshold:
                        log.info("%s (p=%s) => %s because of phonemes! (%s) %s", token, proba, swear_word, score, trace)
                        merged_tokens.append((swear_word, 1 - score))
                        found_match = True
                        break

                if found_match:
                    break

            # final processing of tokens
            self.process_merged_tokens(merged_tokens)

    @staticmethod
    def on_new_segment(ctx, n_new, user_data, instance) -> None:
        instance.new_segment_callback(ctx, n_new)
