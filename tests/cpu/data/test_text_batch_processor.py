"""The in-process text tokenize path: the batched processor on encoder threads gives the row processor's ids, order and
rejections, and ``tokenize_dataset`` takes it only for a fast HF tokenizer under the ``hf`` backend."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_rows
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import batch_encodes_text, build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

CORPUS = [
    "The quick brown fox jumps over the lazy dog. 12345 67",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 中文字符",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "A line with <|eot|> inside it, and <|eot|><|eot|> twice.",
]


def _byte_level_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|eot|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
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
    assert batch_encodes_text(tokenizer)
    row = build_text_row_processor(tokenizer, max_length=24, append_eos=append_eos, truncate=truncate)
    # The row path returns a rejection row the bake's filter then drops.
    expected = [out for out in (row({"text": text}) for text in TEXTS) if is_valid_example(out)]
    assert len(expected) == len(TEXTS) - 3  # "", None and 7; whitespace is text
    batch = build_text_batch_processor(
        tokenizer, max_length=24, threads=threads, append_eos=append_eos, truncate=truncate
    )({"text": TEXTS})
    assert batch["input_ids"] == [out["input_ids"] for out in expected]
    assert batch["attention_mask"] == [out["attention_mask"] for out in expected]
    # The special token's text encodes as the special token, as the row call does.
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
    assert not batch_encodes_text(tokenizer)

    class Proxy:  # reports the wrapped class, as the gigatoken proxy does
        def __init__(self, wrapped):
            self.backend_tokenizer = wrapped.backend_tokenizer

    assert not batch_encodes_text(Proxy(_byte_level_tokenizer()))


@pytest.mark.parametrize("pack", [True, False])
def test_tokenize_dataset_takes_the_in_process_path_with_the_row_paths_rows(monkeypatch, pack):
    tokenizer = _byte_level_tokenizer()
    dataset = Dataset.from_dict({"text": [text if isinstance(text, str) else "" for text in TEXTS]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=24, num_proc=2, pack_sequences=pack
    )
    fast = tokenize_dataset(dataset, tokenizer, config)
    with monkeypatch.context() as patched:
        patched.setattr(tokenization, "batch_encodes_text", lambda _tokenizer: False)
        slow = tokenize_dataset(dataset, tokenizer, config)
    row = build_text_row_processor(tokenizer, max_length=24, truncate=not pack)
    expected = [out["input_ids"] for out in (row({"text": text}) for text in dataset["text"]) if is_valid_example(out)]
    assert fast["input_ids"] == expected == slow["input_ids"]
    assert ("attention_mask" in fast.column_names) is not pack
    assert "attention_mask" in slow.column_names
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", ""]}), tokenizer, config)
