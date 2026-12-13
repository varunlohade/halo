# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @varunlohade
- Branch of the public fork that holds the final code: work-inkling-clean

## What changed and why

At 8k tokens, Inkling-2-Mini's LoRA SFT step launched about 40,500 GPU kernels and spent nearly half its GPU time in eager elementwise and copy ops. We fuse those chains, so data crosses GPU memory fewer times, and remove needless copies. Launches fall to about 16,600. The formulas do not change.

- **Weightless RMSNorm:** goes through Halo's native RMSNorm kernel.
- **Seven fused Triton kernel files** in `halo/kernels/`: `softcapped_glu.py`, `block_residual.py`, `message_gate.py`, `l2_clip.py`, `short_convolution.py`, `output_gate.py` and `attention_sink.py`.
- **Relative attention:** splits its rows once per input instead of slicing each one, and emits its position logits contiguous.

- **Gradient checkpointing:** Halo's existing plan (`gradient_checkpointing_plan`) measures step 2 fully checkpointed, then checkpoints only the decoder layers that 85% of device memory needs. It used to refuse Inkling-2-Mini, which runs layers 6 to 17 three times per forward. Now it prices each looped layer once per pass, picks layers one at a time, and accepts rows that all hold exactly `max_length` tokens as uniform, as packed rows are. It runs by default for a looped model in one process, and an explicit `gradient_checkpointing_plan: off` turns it off. The benchmark's YAML still sets `gradient_checkpointing: true`, as the organizers' 11 December rulings require; on 13 December they confirmed that counting full-length rows as uniform is fine.
- **Output head:** Inkling's head has 200,058 rows, not a multiple of 8, so cuBLAS fell back to a slow align-2 GEMM kernel. A frozen head now runs on a zero-padded copy of its weight and cuts the extra logits off. The padded rows get a zero gradient.
- **Data preparation:** a raw-text bake on a fast HF tokenizer encodes whole batches with the tokenizer's Rust batch encoder on threads, in workers of 4 threads, and drops empty rows in the same pass. Same encoder, same ids.

The model-side code is in `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py`. The Triton kernels compile at model load. Each has an off switch, `HALO_FUSED_<NAME>=0`, and CPU and GPU tests against the upstream maths. No path in `.github/sensitive-paths` changes.

## Result

Tokens per second per GPU, the geometric mean over the reference row's points: 2430.5 without the change, 4824.7 with it, a gain of 1.985x (+98.5%). Measured on one H200 with `compare.py run` at commit `f87d6b56`, 3 interleaved repeats per side, seed 42, 25 steps per launch. Every loss and data check passed on every repeat. Seq 32k does not fit on either side and is not measured. Later commits change tests and the form of one check in the head code, not what runs on this row.

| Point | Base | Head | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1152.2 | 2219.6 | 1.926x |
| seq 1k, largest batch that fits (16) | 2693.1 | 5945.1 | 2.208x |
| seq 2k, batch 1 | 2194.2 | 4237.0 | 1.931x |
| seq 2k, largest batch that fits (8) | 2855.0 | 5919.9 | 2.074x |
| seq 4k, batch 1 | 2660.6 | 6014.9 | 2.261x |
| seq 4k, largest batch that fits (5) | 2885.4 | 5716.8 | 1.981x |
| seq 8k, batch 1 | 2725.6 | 5366.3 | 1.969x |
| seq 8k, largest batch that fits (2) | 2799.2 | 5179.0 | 1.850x |
| seq 16k, batch 1 | 2599.7 | 4478.2 | 1.723x |
| seq 16k, largest batch that fits (1) | 2599.7 | 4478.2 | 1.723x |

The checkpointing plan resolved to no checkpointing at 1k and 2k batch 1, part of the layers at 4k and 8k batch 1, and full checkpointing at 16k and the largest batches.

### Data preparation

Measured with `compare.py run` on 16 pinned CPUs of an AMD EPYC 7R13, 3 interleaved repeats per side. Every check passed on every repeat, the batch digests included.

| Row | Base | Head | Speedup |
|---|---|---|---|
| inkling2-small-tokenization-cpu16 (text-tokens/s) | 3,796,974 | 6,223,928 | 1.639x |
| inkling2-small-data-processing-cpu16 (rows/s) | 3,174.5 | 5,327.4 | 1.678x |

The same code gives the base's digests on the tokenization rows of gpt-oss-20b, gemma4-26b-a4b, mistral-small-4, nemotron-3.5-lightning, qwen3-4b, muse-glimmer-30b and muse-spark-open.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One H200, about 4 minutes from an empty cache. The full comparison is `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd`.

## What it builds on

Nothing outside Halo. The RMSNorm change routes Inkling's weightless norm onto Halo's own native RMSNorm kernel.

## Limits

- The gain is smallest at 16k and the largest batches (1.72x to 2.21x), where memory leaves the checkpointing plan no room.
- The checkpointing plan runs by default for a looped model in one process, when `gradient_checkpointing_plan` is unset (explicit `off` turns it off); an explicit `gradient_checkpointing_kwargs.every_n_layers` keeps the configured policy. After step 2 the losses differ from full checkpointing by rounding, inside every kit check.
- Rows count as uniform for the plan only when every row holds exactly `max_length` tokens and a shard holds two full micro-batches. The benchmark's rows are of that kind; Inkling-2-Mini's own recipe packs its rows anyway.
- FlexAttention tiles we tuned on Hopper are left out. Inside training they doubled the step-1 gradient norm at seq 2k, batch 1 (0.839 against the base's 0.420), although the same tiles match an fp32 run on captured attention inputs. We did not find why. Without them the step-1 gradients sit inside the base's own rounding noise, and the mean loss differs from the base's by at most 0.22% (the kit allows 0.5%).
- Measured on H200 only, for 25 steps. Other GPUs, multi-GPU rows and longer training were not tested.
- The kernels are CUDA-only; CPU runs keep upstream's ops.

## Acknowledgment

- Rules read and accepted by: @varunlohade, 2026-12-09
