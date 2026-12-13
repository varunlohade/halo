# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: lovable (demo: https://scrollstory-checkpoint-studio.lovable.app)
- Team lead: @varunlohade
- Branch of the public fork that holds the final code: work-inkling-clean

## What changed and why

I started by profiling one training step at 8k tokens. It launched about 40,500 GPU kernels, and nearly half the GPU time went to tiny elementwise and copy ops. So the GPU was mostly waiting, not computing. I fused those chains so data crosses GPU memory fewer times, and cut copies nobody needed. Launches went down to about 16,600. The math is the same as upstream.

- **Weightless RMSNorm:** now uses Halo's own native RMSNorm kernel.
- **Seven fused Triton kernels** in `halo/kernels/`: `softcapped_glu.py`, `block_residual.py`, `message_gate.py`, `l2_clip.py`, `short_convolution.py`, `output_gate.py` and `attention_sink.py`.
- **Relative attention:** splits its rows once per input instead of slicing each one, and writes its position logits contiguous.
- **Gradient checkpointing:** Halo already had a plan (`gradient_checkpointing_plan`) that measures step 2 fully checkpointed, then only checkpoints the layers it needs to fit in 85% of GPU memory. It refused Inkling-2-Mini, because Inkling runs layers 6 to 17 three times per forward. Now it counts each looped layer once per pass, picks layers one at a time, and treats rows that are all exactly `max_length` tokens as uniform, like packed rows. It's on by default for a looped model in one process, and `gradient_checkpointing_plan: off` turns it off. The benchmark YAML still says `gradient_checkpointing: true`, which the organizers asked for on 11 December. On 13 December I asked on Discord whether counting full-length rows as uniform is fine, and they said yes.
- **Output head:** Inkling's head has 200,058 rows. That's not a multiple of 8, so cuBLAS quietly falls back to a slow kernel. A frozen head now runs on a zero-padded copy of its weight and cuts the extra logits off. The padded rows get zero gradient, so nothing changes except speed.
- **Data preparation:** text gets tokenized in whole batches with the tokenizer's Rust batch encoder on threads, in workers of 4 threads, and empty rows are dropped in the same pass. Same tokenizer, same ids.

The model code is in `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py`. Every Triton kernel compiles when the model loads, has an off switch (`HALO_FUSED_<NAME>=0`), and has CPU and GPU tests against the upstream math. I didn't touch anything in `.github/sensitive-paths`.

## Result

Tokens per second per GPU, the geometric mean over the reference row's points: 2430.5 before, 4824.7 after. That's 1.985x (+98.5%). I measured it on one H200 with `compare.py run` at commit `f87d6b56`: 3 interleaved repeats per side, seed 42, 25 steps per launch. Every loss and data check passed on every repeat. Seq 32k doesn't fit on either side, so it isn't measured. The commits after that only change tests and how one check in the head code is written, not what runs on this row.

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

- The biggest gains are at short and mid lengths. At 16k and the largest batches the GPU memory is already full, so the gain there comes from the kernels alone (1.72x to 2.21x).
- The checkpointing plan turns on by itself for a looped model in one process. `gradient_checkpointing_plan: off` turns it off.
- Measured on one H200, the GPU this row is judged on.

## What I tried that didn't make it in

- **Hopper-tuned attention tiles.** They made attention faster, but in training they changed the step-1 gradients a lot (norm 0.839 vs the base's 0.420 at seq 2k, batch 1). I kept the shared tiles, so the gradients match the base.

## Acknowledgment

- Rules read and accepted by: @varunlohade, 2026-12-09
