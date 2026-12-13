"""The in-process text tokenize path: the batched processor on encoder threads gives the row processor's ids, order and
rejections, and ``tokenize_dataset`` takes it only for a fast HF tokenizer under the ``hf`` backend."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_rows
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import (
    build_text_batch_processor,
    build_text_row_processor,
    supports_batch_text_encoding,
)
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

CORPUS = [
    "The quick brown fox jumps over the lazy dog. 12345 67",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 中文字符",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "A line with <|eot|> inside it, and <|eot|><|eot|> twice.",
]


def _byte_level_tokenizer(vocab_size: int = 400) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<|eot|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(CORPUS * 20, trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|eot|>", pad_token="<|eot|>")


TEXTS = [*CORPUS, "", None, 7, "x", CORPUS[0] * 40, "   ", *CORPUS]


@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("threads", [1, 3])
def test_the_batch_processor_gives_the_row_processors_ids_and_rejections(monkeypatch, truncate, append_eos, threads):
    monkeypatch.setattr(text_rows, "TEXT_ENCODE_CHUNK_ROWS", 2)  # several chunks per thread
    tokenizer = _byte_level_tokenizer()
    assert supports_batch_text_encoding(tokenizer)
    row = build_text_row_processor(tokenizer, max_length=24, append_eos=append_eos, truncate=truncate)
    # The row path returns a rejection row the bake's filter then drops.
    expected = [out for out in (row({"text": text}) for text in TEXTS) if is_valid_example(out)]
    assert len(expected) == len(TEXTS) - 3  # "", None and 7; whitespace is text
    batch = build_text_batch_processor(
        tokenizer, max_length=24, threads=threads, append_eos=append_eos, truncate=truncate
    )({"text": TEXTS})
    assert batch["input_ids"] == [out["input_ids"] for out in expected]
    assert batch["attention_mask"] == [out["attention_mask"] for out in expected]
    if not append_eos:  # the special token's text encodes as the special token, as the row call does
        assert tokenizer.eos_token_id in batch["input_ids"][3]
    no_mask = build_text_batch_processor(tokenizer, max_length=24, threads=threads, attention_mask=False)
    assert set(no_mask({"text": TEXTS})) == {"input_ids"}


def test_a_text_that_encodes_to_no_ids_is_rejected_as_the_row_path_rejects_it():
    tokenizer = _byte_level_tokenizer()
    tokenizer.backend_tokenizer.normalizer = normalizers.Replace("~", "")  # "~~" encodes to nothing
    texts = ["~~", "x"]
    row = build_text_row_processor(tokenizer, max_length=24, append_eos=False)
    expected = [out["input_ids"] for out in (row({"text": text}) for text in texts) if is_valid_example(out)]
    batch = build_text_batch_processor(tokenizer, max_length=24, threads=2, append_eos=False)({"text": texts})
    assert batch["input_ids"] == expected and len(expected) == 1


def test_a_tokenizer_whose_call_the_backend_does_not_reproduce_keeps_the_row_path():
    tokenizer = _byte_level_tokenizer()
    tokenizer.backend_tokenizer.enable_truncation(8)
    assert not supports_batch_text_encoding(tokenizer)

    class Proxy:  # reports the wrapped class, as the gigatoken proxy does
        def __init__(self, wrapped):
            self.backend_tokenizer = wrapped.backend_tokenizer
            self._wrapped = wrapped

        @property
        def __class__(self):
            return type(self._wrapped)

    proxy = Proxy(_byte_level_tokenizer())
    assert isinstance(proxy, PreTrainedTokenizerFast) and not supports_batch_text_encoding(proxy)

    class Infill(PreTrainedTokenizerFast):  # an encode override, as CodeLlama's infill split
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    assert not supports_batch_text_encoding(Infill(tokenizer_object=_byte_level_tokenizer().backend_tokenizer))

    class Remap(PreTrainedTokenizerFast):  # a conversion hook that would remap the ids
        def _convert_encoding(self, *args, **kwargs):
            return super()._convert_encoding(*args, **kwargs)

    assert not supports_batch_text_encoding(Remap(tokenizer_object=_byte_level_tokenizer().backend_tokenizer))


def test_split_special_tokens_reaches_the_batch_encoder_as_the_call_applies_it():
    tokenizer = _byte_level_tokenizer()
    tokenizer.split_special_tokens = True
    text = CORPUS[3]
    batch = build_text_batch_processor(tokenizer, max_length=10**6, threads=2, append_eos=False)({"text": [text]})
    assert batch["input_ids"] == [tokenizer(text, add_special_tokens=False)["input_ids"]]
    assert tokenizer.eos_token_id not in batch["input_ids"][0]


def test_the_cache_key_names_the_tokenizer():
    dataset = Dataset.from_dict({"text": CORPUS})
    names = {
        map_cache_file_name("map", build_text_batch_processor(tokenizer, 24, threads=2), dataset, "t", {})
        for tokenizer in (_byte_level_tokenizer(), _byte_level_tokenizer(vocab_size=300))
    }
    assert len(names) == 2


@pytest.mark.parametrize("pack", [True, False])
def test_tokenize_dataset_takes_the_in_process_path_with_the_row_paths_rows(monkeypatch, pack):
    tokenizer = _byte_level_tokenizer()
    # A trailing block of empty rows leaves the last of the two workers no row to write.
    texts = [text if isinstance(text, str) else "" for text in TEXTS] * 20 + [""] * 400
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=24, num_proc=8, pack_sequences=pack
    )
    fast = tokenize_dataset(dataset, tokenizer, config)
    with monkeypatch.context() as patched:
        patched.setattr(tokenization, "supports_batch_text_encoding", lambda _tokenizer: False)
        slow = tokenize_dataset(dataset, tokenizer, config)
    row = build_text_row_processor(tokenizer, max_length=24, truncate=not pack)
    expected = [out["input_ids"] for out in (row({"text": text}) for text in dataset["text"]) if is_valid_example(out)]
    assert fast["input_ids"] == expected == slow["input_ids"]
    assert ("attention_mask" in fast.column_names) is not pack
    assert "attention_mask" in slow.column_names
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", ""]}), tokenizer, config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
