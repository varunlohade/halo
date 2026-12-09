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

Inkling-2-Mini's LoRA SFT step spent much of its time in long chains of small fp32 elementwise ops. Three changes run them as fused Triton kernels with the same maths. The weightless RMSNorm (the q norm and the norms inside the attention residuals and the message gate) now goes through Halo's native RMSNorm kernel. The experts' softcapped SwiGLU runs as one kernel pair in a new file, `halo/kernels/softcapped_glu.py`, installed as the module's `forward` by the Inkling family patch, so the expert layer picks it up with no change to shared code. The block and message attention residuals run as one kernel pair, `halo/kernels/block_residual.py`, that reads the states in place and recomputes their norm in the backward instead of keeping stacked fp32 copies. No path in `.github/sensitive-paths` changes, and each kernel has an off switch (`HALO_FUSED_SOFTCAPPED_GLU`, `HALO_FUSED_BLOCK_RESIDUAL`) and CPU and GPU tests against the upstream maths.

## Result

Tokens per second per GPU, the geometric mean over the reference row's points: 2448.9 without the change, 3242.2 with it. Measured on one H200 with `compare.py run`, 3 interleaved repeats per side, seed 42, 25 steps per launch. Every loss and data check passed on every repeat. Seq 32k does not fit on either side and is not measured.

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1166.7 | 1289.3 |
| seq 1k, largest batch that fits (16) | 2709.0 | 3716.1 |
| seq 2k, batch 1 | 2208.1 | 2525.7 |
| seq 2k, largest batch that fits (8) | 2873.4 | 4024.3 |
| seq 4k, batch 1 | 2681.5 | 3766.1 |
| seq 4k, largest batch that fits (5) | 2905.9 | 4079.7 |
| seq 8k, batch 1 | 2747.2 | 3815.4 |
| seq 8k, largest batch that fits (2) | 2820.1 | 3919.2 |
| seq 16k, batch 1 | 2616.5 | 3537.6 |
| seq 16k, largest batch that fits (1) | 2616.5 | 3537.6 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One H200, about 10 minutes from an empty cache. The full comparison is `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd`.

## What it builds on

Nothing outside Halo. The RMSNorm change routes Inkling's weightless norm onto Halo's own native RMSNorm kernel.

## Limits

The smallest gain is at seq 1k, batch 1, where the step is bound by kernel launches on the CPU rather than by GPU work. The kernels are CUDA-only; CPU runs keep upstream's ops. Measured on H200 only. The multi-GPU expert-parallel path picks up the SwiGLU kernel through the same module `forward`, but no multi-GPU row was measured.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
