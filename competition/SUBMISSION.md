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
- **Relative attention:** splits its rows once per input instead of slicing each one, emits its position logits contiguous, and runs FlexAttention at tiles measured on Hopper. Other GPUs keep their tiles.

The model-side code is in `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py`. The Triton kernels compile at model load. Each has an off switch, `HALO_FUSED_<NAME>=0`, and CPU and GPU tests against the upstream maths. No path in `.github/sensitive-paths` changes.

## Result

Tokens per second per GPU, the geometric mean over the reference row's points: 2444.8 without the change, 4720.9 with it, a gain of 1.931x (+93.1%). Measured on one H200 with `compare.py run`, 3 interleaved repeats per side, seed 42, 25 steps per launch. Every loss and data check passed on every repeat. Seq 32k does not fit on either side and is not measured.

| Point | Base | Head | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1165.1 | 1471.3 | 1.263x |
| seq 1k, largest batch that fits (16) | 2703.6 | 6481.7 | 2.397x |
| seq 2k, batch 1 | 2221.1 | 2893.5 | 1.303x |
| seq 2k, largest batch that fits (8) | 2863.5 | 6563.2 | 2.292x |
| seq 4k, batch 1 | 2679.5 | 5159.6 | 1.926x |
| seq 4k, largest batch that fits (5) | 2896.5 | 6455.8 | 2.229x |
| seq 8k, batch 1 | 2736.6 | 5835.6 | 2.132x |
| seq 8k, largest batch that fits (2) | 2810.0 | 6082.6 | 2.165x |
| seq 16k, batch 1 | 2609.4 | 5439.2 | 2.084x |
| seq 16k, largest batch that fits (1) | 2609.4 | 5439.2 | 2.084x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One H200, about 4 minutes from an empty cache. The full comparison is `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd`.

## What it builds on

Nothing outside Halo. The RMSNorm change routes Inkling's weightless norm onto Halo's own native RMSNorm kernel.

## Limits

- The gain is smallest at batch 1 on short rows (1.263x at seq 1k, 1.303x at seq 2k), where the CPU launching kernels bounds the step.
- At seq 2k, batch 1 the step-1 gradient norm reads 0.839 against the base's 0.420, with the first losses within 0.1%. The mean loss differs by 0.41%; the kit allows 0.5%. We did not isolate the cause. Elsewhere the step-1 norms agree within 5%.
- Measured on H200 only, for 25 steps. Other GPUs, multi-GPU rows and longer training were not tested. The attention tiles are tuned for Hopper.
- The kernels are CUDA-only; CPU runs keep upstream's ops.

## Acknowledgment

- Rules read and accepted by: @varunlohade, 2026-12-09
