"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.models.introspection.context_window import is_bounded_length

# Documents per encode call a thread takes: small enough to spread a batch over every thread, large enough that the
# call's own overhead stays small.
TEXT_ENCODE_CHUNK_ROWS = 256
_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def finish_text_ids(ids: list[int], max_length: int, eos_id: int | None, add_eos: bool, truncate: bool) -> list[int]:
    """A document's ids with its trailing EOS, cut to ``max_length`` under ``truncate`` with the last slot kept for
    EOS, so an at/over-max_length document keeps it."""
    if truncate:
        cap = max_length - 1 if add_eos else max_length
        if len(ids) > cap:
            ids = ids[:cap]
    return ids + [eos_id] if add_eos else ids


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        ids = finish_text_ids(ids, max_length, eos_id, append_eos and eos_id is not None, truncate)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def supports_batch_text_encoding(tokenizer: Any) -> bool:
    """A fast HF tokenizer whose call encodes as :class:`PreTrainedTokenizerFast` does, through a backend with no
    truncation or padding set, so the backend's ``encode_batch_fast`` returns the ids that call does. ``type`` is read,
    as a proxy that swaps the encoder reports the wrapped class, and a subclass that overrides the call, its
    ``_encode_plus`` (CodeLlama's infill split) or ``_convert_encoding`` (which would remap the ids) is refused."""
    cls = type(tokenizer)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return (
        issubclass(cls, PreTrainedTokenizerFast)
        and cls.__call__ is PreTrainedTokenizerFast.__call__
        and cls._encode_plus is PreTrainedTokenizerFast._encode_plus
        and cls._convert_encoding is PreTrainedTokenizerFast._convert_encoding
        and backend is not None
        and backend.truncation is None
        and backend.padding is None
    )


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    threads: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    attention_mask: bool = True,
) -> Callable[[dict[str, list]], dict[str, list]]:
    """Batched :func:`build_text_row_processor` for a tokenizer :func:`supports_batch_text_encoding` takes: it drops
    the rows the row processor rejects instead of returning rejection rows, and encodes the rest with the backend's
    ``encode_batch_fast`` on ``threads`` threads. The encoder releases the GIL, so the threads run in parallel without
    ``TOKENIZERS_PARALLELISM``. ``attention_mask=False`` leaves out the all-ones mask packing drops."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Read here, so the map's cache key holds it: it decides how a special token's text in a row encodes.
    split_special_tokens = tokenizer.split_special_tokens

    def process_batch(batch: dict[str, list]) -> dict[str, list]:
        backend = tokenizer.backend_tokenizer
        # The call sets it from the tokenizer on every encode; a worker's unpickled backend has lost it.
        backend.encode_special_tokens = split_special_tokens

        def encode(texts: list[str]) -> list[list[int]]:
            return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]

        texts = [text for text in batch.get(text_field) or () if isinstance(text, str) and text]
        chunks = [texts[i : i + TEXT_ENCODE_CHUNK_ROWS] for i in range(0, len(texts), TEXT_ENCODE_CHUNK_ROWS)]
        with ThreadPoolExecutor(max(1, min(threads, len(chunks)))) as pool:
            encoded = [ids for part in pool.map(encode, chunks) for ids in part]
        rows = [ids for ids in (finish_text_ids(ids, max_length, eos_id, add_eos, truncate) for ids in encoded) if ids]
        out = {"input_ids": rows}
        if attention_mask:
            out["attention_mask"] = [[1] * len(ids) for ids in rows]
        return out

    return process_batch
