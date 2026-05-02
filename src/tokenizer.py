"""BPE Tokenizer — training and inference using HuggingFace tokenizers."""

import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders
from tokenizers.normalizers import NFC

from .config import SPECIAL_TOKENS


# GPT-4 style pre-tokenization regex
PRE_TOKENIZE_REGEX = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


class FabulisteTokenizer:
    """Wrapper around a BPE tokenizer with special tokens for fable generation."""

    def __init__(self, tokenizer_path: str | Path | None = None):
        self._special_tokens = list(SPECIAL_TOKENS.values())
        if tokenizer_path is not None:
            self._tokenizer = Tokenizer.from_file(str(Path(tokenizer_path) / "tokenizer.json"))
            self._tokenizer.decoder = decoders.ByteFallback()
        else:
            self._tokenizer = None

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def bos_id(self) -> int:
        return self._tokenizer.token_to_id(SPECIAL_TOKENS["bos"])

    @property
    def eos_id(self) -> int:
        return self._tokenizer.token_to_id(SPECIAL_TOKENS["eos"])

    @property
    def pad_id(self) -> int:
        return self._tokenizer.token_to_id(SPECIAL_TOKENS["pad"])

    def special_token_id(self, name: str) -> int:
        return self._tokenizer.token_to_id(SPECIAL_TOKENS[name])

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        encoding = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return encoding.ids

    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[list[int]]:
        encodings = self._tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)
        return [e.ids for e in encodings]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_fable(
        self, titre: str, fable: str, morale: str, intention: str | None = None
    ) -> list[int]:
        """Encode a fable with structured special tokens."""
        tokens = [self.bos_id]
        tokens.append(self.special_token_id("titre"))
        tokens.extend(self.encode(titre))
        if intention:
            tokens.append(self.special_token_id("intention"))
            tokens.extend(self.encode(intention))
        tokens.append(self.special_token_id("fable"))
        tokens.extend(self.encode(fable))
        tokens.append(self.special_token_id("morale"))
        tokens.extend(self.encode(morale))
        tokens.append(self.eos_id)
        return tokens

    def save(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(path / "tokenizer.json"))
        with open(path / "special_tokens.json", "w") as f:
            json.dump(SPECIAL_TOKENS, f, ensure_ascii=False, indent=2)

    @classmethod
    def train(
        cls,
        files: list[str],
        vocab_size: int = 32768,
        output_path: str = "tokenizer",
    ) -> "FabulisteTokenizer":
        """Train a BPE tokenizer from text files."""
        special_tokens = list(SPECIAL_TOKENS.values())

        tokenizer = Tokenizer(models.BPE())
        tokenizer.normalizer = NFC()
        tokenizer.pre_tokenizer = pre_tokenizers.Split(
            pattern=PRE_TOKENIZE_REGEX, behavior="isolated", invert=False
        )
        tokenizer.decoder = decoders.ByteFallback()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        tokenizer.train(files, trainer)

        # Post-processor: add BOS automatically
        bos_id = tokenizer.token_to_id(SPECIAL_TOKENS["bos"])
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{SPECIAL_TOKENS['bos']}:0 $A:0",
            special_tokens=[(SPECIAL_TOKENS["bos"], bos_id)],
        )

        instance = cls.__new__(cls)
        instance._special_tokens = special_tokens
        instance._tokenizer = tokenizer
        instance.save(output_path)
        return instance
