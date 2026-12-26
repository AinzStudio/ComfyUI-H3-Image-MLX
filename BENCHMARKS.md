# Original local v0.1 evidence — Apple silicon

These anonymized observations come from the original locally installed v0.1 (before its paths were made configurable), tested 2026-12-26 on M5 Max with 128 GiB unified memory, ComfyUI 0.50.0 / frontend 1.62.3 and the supported H3 MLX distribution 0.4.1 (internal runtime label 0.4.0), MLX 0.32.5. **They are not new benchmark measurements of the portable candidate.**

Original BF16 checkpoint, same prompt, inputs, target resolution, seeds and Torch CPU RNG per comparison; MLX VAE; all six native PDD steps; matching precision settings. The requested output was 1536 × 1024 (internal canvas 2496 × 1664). Each alternating cold-process measurement used matched cache conditions. No prompts, references or generated images from these tests are included.

| Mode | Engine time (s) | Full execution (s) | Peak MLX allocation (GiB) | Peak worker physical footprint (GiB) |
|---|---:|---:|---:|---:|
| Text-to-image, adapter A | 50.30 | 51.99 | 37.46 | 38.49 |
| Text-to-image, standalone CLI A | 51.47 | 53.29 | 37.46 | 38.53 |
| Text-to-image, standalone CLI B | 51.97 | 53.80 | 37.48 | 38.48 |
| Text-to-image, adapter B | 52.31 | 53.97 | 37.46 | 38.49 |
| Two-reference edit, standalone CLI | 204.59 | 206.50 | 39.32 | 40.73 |
| Two-reference edit, adapter App Mode | 201.72 | 203.95 | 39.32 | 40.86 |

Mean text-to-image engine time: CLI 51.72 s, adapter 51.30 s. These small samples demonstrate comparable execution, not a statistically established speedup. Full execution measures the whole CLI process or whole ComfyUI workflow; loading and saving boundaries differ. MLX allocation and physical footprint overlap and must not be added.

- **Fidelity:** matching native PNG hashes for both comparison modes; decoded ComfyUI saves differed from the corresponding CLI outputs by 0 pixels (maximum channel difference 0). This is parity against the same local MLX runtime, not against another backend such as CUDA.
- **Warm residency:** after an idle gap of 600.03 s, 120 external observations showed roughly 37.39–37.53 GiB physical worker footprint, all 50 main blocks retained, zero newly loaded blocks on the second actual inference (30.64 s). Reused workflow results were not counted as inference. The unload terminated the worker, with system-available memory changing from 61.94 to 99.41 GiB.
- **Cross-workflow residency:** single-reference edit → text-to-image after 601.81 s, 50 main blocks resident, zero newly loaded blocks, corresponding text output still matched its standalone baseline.
- **Control tests:** preload / repeated preload, repeated unload, nonresident mode, cross-instance cache lock, cancellation and parent-exit cleanup were exercised in the original local version. Short integration smoke tests included two-reference edit and image-to-video handoff. These are functionality checks, not general speed or 16-reference scalability claims.

A separate portability check of the candidate covers configuration, path handling, source syntax, memory guards and sanitized example schema. Twelve non-inference tests passed, and an actual installed-runtime startup/EOF smoke test with empty dummy model directories confirmed that the configurable worker can start, acquire its cache lock and clean its temporary job. This startup test did not load a checkpoint. An additional isolated ComfyUI API run on the same M5 Max then successfully executed the portable candidate with original BF16 weights and all six native steps: output 1024 × 1024; engine 36.31 s; full execution approximately 40.14 s; peak MLX allocation 37.52 GiB; 50 main blocks loaded; worker exited at completion with keep-resident disabled. This is a single smoke test at a different resolution and prompt, not a timing comparison to the table or a guarantee of cross-machine installation.
