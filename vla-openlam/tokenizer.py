"""Use the OpenPI tokenizer directly with an explicit local SentencePiece file."""

from pathlib import Path

import sentencepiece
from openpi.models.tokenizer import PaligemmaTokenizer


class LocalTokenizer(PaligemmaTokenizer):
    def __init__(self, path):
        self._max_len = 200
        self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=Path(path).read_bytes())
        if self._tokenizer.vocab_size() > 257152:
            raise ValueError("Unexpected PaliGemma vocabulary size")
