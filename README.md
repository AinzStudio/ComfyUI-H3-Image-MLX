# ComfyUI-H3-Image-MLX · v0.1
An independent, local **original BF16 MiniMax H3 Image** adapter for ComfyUI on Apple silicon. Powered by MiniMax-H3-Image, via [Devin Lai's MLX runtime](https://huggingface.co/devin-lai/MiniMax-H3-Image-mlx). It uses the native six-step PDD schedule and the runtime's Torch CPU RNG and MLX VAE defaults. This is a bridge, not a new checkpoint or an official MiniMax or ComfyUI release.

- Text-to-image and ordered reference-image editing, with standard ComfyUI IMAGE output.
- Reference inputs can grow to 16 images (total across inputs and batches); one and two reference images were tested in the original local implementation.
- Separate Python subprocess keeps MLX allocations out of ComfyUI's interpreter and optionally retains the original 50 DiT blocks between runs.
- Explicit preload, status, unload, cancellation and best-effort cleanup on parent exit. If a queued workflow contains an optional H3 Metal video's `H3cGenerate`, only this bridge's image worker is released.
- Four sample workflows with App Mode and graph mode. [Measured local V0.1 evidence](BENCHMARKS.md) is separate from portable-package validation.

## Before installing

- Native arm64 macOS / Apple silicon. The original local version was verified on a 128 GiB M5 Max with ComfyUI 0.50.0 / frontend 1.62.3, host Python 3.13.12, and runtime Python 3.12.16. Use a compatible ComfyUI version with the V3/autogrow node API (`comfy_api.latest`).
- Separate Python runtime. Validated distribution `minimax-h3-image-mlx==0.4.1` reports `h3_mlx.__version__ == "0.4.0"`; MLX 0.32.5, Torch 2.16.0, Transformers 4.57.6. The internal explicit-preload method depends on this runtime version.
- Original BF16 image checkpoint with model index, PDD config, transformer, VAE, processor and tokenizer; the separate H3 BF16 text encoder. Original image and encoder weights together need roughly 135 GB disk space, plus environment/cache; do not duplicate an existing complete encoder. The memory guard starts at 50 GiB free for a cold generation and adds estimates for dimensions/references. 128 GiB is the verified host configuration, not a promise of minimum RAM or identical timings across Macs.
- Review the [image model terms](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) and [text encoder terms](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) first. Their community licenses include territory, commercial, redistribution and acceptable-use limits. They exclude the EU, UK, Republic of Korea and US without separate permission. Use and download only with applicable rights. This repository's Apache-2.0 license covers independent adapter code, not the models or dependencies.

## Install

1. Install a compatible **local** ComfyUI from its [official repository](https://github.com/Comfy-Org/ComfyUI). Put this repository directory, named `ComfyUI-H3-Image-MLX`, inside your active ComfyUI `custom_nodes/`. The ComfyUI host should already have Pillow, NumPy, psutil and Torch as normal ComfyUI dependencies. No changes to core ComfyUI are required.
2. If you already have the exact H3 MLX runtime and original weights installed, reuse them; go straight to step 4. Otherwise create a **separate** virtual environment for the H3 runtime. Do not install MLX runtime dependencies into ComfyUI's Python. The following uses the pinned public source snapshot of the tested distribution. Follow upstream's access rules and [documentation](https://huggingface.co/devin-lai/MiniMax-H3-Image-mlx).

   ```sh
   mkdir -p "$HOME/h3-image"
   cd "$HOME/h3-image"
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install 'huggingface-hub==0.36.2'
   # Authenticate using the official Hub flow only when required by access controls.
   hf download devin-lai/MiniMax-H3-Image-mlx \
     --revision c1384123e94827d91dec9160655a7c1c2447321e \
     --include 'h3_mlx/*' config.json pyproject.toml LICENSE NOTICE \
     --local-dir h3-runtime
   uv pip install './h3-runtime[native]' 'mlx==0.32.5' 'torch==2.16.0' 'transformers==4.57.6'
   h3-mlx doctor
   ```

3. Supply complete local original weights, e.g. from [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) and the `FL2VA/text_encoder/` component of [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). After checking the community agreements and obtaining lawful access, the corresponding pinned model snapshots are:

   ```sh
   # Run only if you have valid access and need the weights. Downloads are large.
   hf download MiniMaxAI/MiniMax-H3-Image \
     --revision 8ced60068623def5b74b4d10558117cb61d6482d \
     --local-dir models/MiniMax-H3-Image
   hf download MiniMaxAI/MiniMax-H3 \
     --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
     --include 'FL2VA/text_encoder/*' \
     --local-dir models/MiniMax-H3
   ```

   These are original files, not the community runtime's packed or quantized download variants. This adapter intentionally rejects release bundles carrying `release.json`. Do not substitute quantized model packs or incomplete model trees. The separate encoder can be reused from an existing H3 Video installation: no need to download video weights.

4. Copy `h3_mlx.example.json` to `h3_mlx.local.json` beside the plugin's Python files. Edit the four paths to match your installation. The example matches the manual install above. This local config is ignored by Git.

   ```json
   {
     "python": "~/h3-image/.venv/bin/python",
     "model": "~/h3-image/models/MiniMax-H3-Image",
     "encoder": "~/h3-image/models/MiniMax-H3/FL2VA/text_encoder",
     "cache": "~/h3-image/cache"
   }
   ```

   Use the **virtual environment interpreter**, not the system Python or shell command. Paths may use `~`, absolute paths, or relative paths (relative to the selected config file). Environment variables override fields: `H3_MLX_PYTHON`, `H3_MLX_MODEL_DIR`, `H3_MLX_ENCODER_DIR`, `H3_MLX_CACHE_DIR`; optional `H3_MLX_CONFIG` selects a different local JSON. If cache is omitted, default is `~/.cache/comfyui-h3-image-mlx`. Use one cache directory across ComfyUI instances so the per-cache lock prevents duplicate resident workers, and keep it outside model folders. Config is read when a new worker starts; unload before changing it. The adapter requires fully local files, sets offline Hugging Face/Transformers settings, and does not start any network service. Run ComfyUI locally.

5. Restart ComfyUI after installing the adapter. Search for **H3 Image MLX**. Open a sample workflow from `examples/` (drag the JSON onto the canvas); the three generation/edit workflows open in App Mode; the management workflow starts in graph mode. For editing, use Load Image to upload the two optional synthetic PNGs in `examples/fixtures/`, or select your own local inputs. The workflow references their basename only; use the supplied file upload or place them in ComfyUI's configured input directory. No sample uses personal media.

## Nodes

| Node / label (v0.1 UI uses Chinese labels) | Purpose |
|---|---|
| `H3ImageMLX` / 生图与编辑 | Prompt (提示词), width (宽度), height (高度), seed (种子), keep resident (生成后常驻), 0–16 reference images. Connect output to Save Image, Preview Image or another IMAGE-compatible node. |
| `H3ImageMLXManage` / 模型管理 | 查看状态 = status, 预加载 = preload, 卸载 = unload. Connect output to PreviewAny or inspect console status. |

For multiple references, refer to them in slot/batch order, e.g. `<Picture 1>` and `<Picture 2>`. Choose a width and height divisible by 32 (32–4096 in the node). The engine may generate on a larger internal canvas and resize to the requested output size; a small requested image is not necessarily a proportional compute reduction. Sample workflows deliberately ship with keep-resident disabled to release memory by default. Enable it when repeatedly generating images on a machine with enough memory; use the management workflow to release after the session.

The image worker is intentionally not kept running alongside an explicitly queued H3 Metal video generation. Optional `H3cGenerate` integration is separate; it is not necessary for image generation and the video node does not come with this package. Release other large local models yourself before generating.

## Troubleshooting

- Missing path / runtime: check the JSON paths, executable permission, arm64 interpreter, and installed runtime distribution. Don't point the engine to the ComfyUI Python.
- Missing reference image: upload the fixture using Load Image, then select it. The graph does not automatically import external files.
- Low memory: unload the adapter, close other models and reduce references. The guard is an estimate, not a universal memory limit.
- Runtime version mismatch: use the tested distribution (0.4.1). Preloading depends on its private block APIs; newer versions are unqualified.
- Cancellation/timeout: cancel the prompt, confirm the worker has stopped or use unload, then retry. The subprocess terminates on interrupted generation. Avoid manually deleting an active cache directory.
- To uninstall: unload, stop ComfyUI, remove only this custom node folder, then restart ComfyUI. The standalone runtime/model directories are unaffected.

## Validation and scope

The original local V0.1 was exercised end to end on Apple silicon. See [BENCHMARKS.md](BENCHMARKS.md) for locally measured numerical evidence. The portable candidate keeps the same inference and lifecycle logic except for resolving/validating independent installation paths and checking the qualified runtime distribution. The non-inference suite (12 tests) passed. An isolated startup/EOF smoke test also passed under the actual installed H3 runtime, with dummy model directories: the worker initialized its cache lock and cleaned up its temporary job without loading a checkpoint. An independent isolated ComfyUI API test of the portable candidate also completed a real 1024 × 1024 original BF16, six-step text-to-image workflow, saved a valid PNG and exited the worker on request: 36.31 s engine time, approximately 40.14 s full execution, 37.52 GiB peak MLX allocation. This is a single smoke test on the same M5 Max, not a general hardware or cross-version compatibility certification.

Run non-inference tests with ordinary Python 3.10+; the suite does not launch a model or require the model weights:

```sh
python -B -m unittest discover -s tests -v
```

No weights, upstream implementations, runtime environments, private generated media or internal inference logs are bundled. No LoRA/quantized inference support, web services, custom sampling schedules, or publishing to Comfy Registry is claimed. See [NOTICE](NOTICE), [LICENSE](LICENSE).

## 中文简要说明

这是 ComfyUI 的本地 H3 Image MLX 桥接插件，不是模型本身。默认以原始 BF16 权重、原生六步生成，支持文生图、有序参考图编辑及模型驻留/释放。ComfyUI 和 H3 使用各自的 Python 环境。上面第 4 步配置四个路径后，重启 ComfyUI，导入 examples 中的四个工作流即可操作；编辑工作流先载入附带的几何测试图或自己的参考图。便携路径版本已在隔离的 ComfyUI 实例中通过一次完整 BF16 文生图与卸载复测；尚未在其他机器上验证。模型授权与插件代码许可证互不替代。
