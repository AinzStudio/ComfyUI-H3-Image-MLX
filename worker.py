"""Run only under the installed H3 MLX interpreter. JSON lines over inherited pipes."""
import fcntl
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from h3_mlx.config import load_sigmas
from h3_mlx.dit import DiT
from h3_mlx.runtime import Pipeline, configure_memory, memory_stats

WIRE = sys.stdout
sys.stdout = sys.stderr


def send(**data):
    print(json.dumps(data), file=WIRE, flush=True)


def watch_parent(parent, directory):
    while os.getppid() == parent:
        time.sleep(0.5)
    # Also release Metal if Comfy dies in the middle of a long inference.
    shutil.rmtree(directory, ignore_errors=True)
    os._exit(0)


class Steps(logging.Handler):
    def emit(self, record):
        if isinstance(record.msg, str) and record.msg.startswith("DiT step "):
            send(progress=record.args[0], total=7)


def preload(pipe):
    # H3 MLX 0.4 has a lazy Pipeline. Use its own loader and cache for explicit preload.
    if pipe.model is None:
        configure_memory()
        model = DiT(pipe.model_path, **pipe.dit_options)
        model.prepare_modulation(load_sigmas(pipe.model_path))
        for i in range(model.config.num_layers):
            model._block(f"blocks.{i}")
            send(progress=i + 1, total=model.config.num_layers)
        if len(model.blocks) != model.config.num_layers:
            raise MemoryError("DiT 缓存无法容纳全部权重，请检查可用统一内存。")
        pipe.model = model


def generate(pipe, directory, req):
    _, record = pipe.generate(
        req["prompt"], width=req["width"], height=req["height"], seed=req["seed"],
        images=[directory / f"ref{i}.png" for i in range(req["count"])],
        output=directory / "result.png",
    )
    # Keep workflow history free of model paths, prompts and temporary file names.
    report = {key: record[key] for key in (
        "png_sha256", "timings", "memory", "canvas", "steps", "rng", "valid_denoising",
        "sigmas", "vae", "vae_backend",
        "dit_was_resident", "dit_metrics", "dit_effective", "conditioning_cache_hit",
        "refiner_cache_hit", "reference_sha256",
    )}
    report["precision"] = record["environment"]["precision_environment"]
    report["weight_storage"] = record["dit"]["weight_storage"]
    report["encoder_bits"] = record["encoder"]["bits"]
    return report


def main():
    # These absolute paths are set and validated by the Comfy bridge.
    cache = Path(os.environ["H3_MLX_CACHE_DIR"])
    model = Path(os.environ["H3_MLX_MODEL_DIR"])
    encoder = Path(os.environ["H3_MLX_ENCODER_DIR"])
    if version("minimax-h3-image-mlx") != "0.4.1":
        raise RuntimeError("Install the validated minimax-h3-image-mlx distribution 0.4.1; other versions are not qualified.")
    directory = Path.cwd()
    if directory.parent != cache.resolve() or not directory.name.startswith("comfy-job-"):
        raise RuntimeError("Run worker only from the ComfyUI H3 Image node.")
    threading.Thread(target=watch_parent, args=(int(sys.argv[1]), directory), daemon=True).start()
    logger = logging.getLogger("h3_mlx.runtime")
    logger.setLevel(logging.INFO)
    logger.addHandler(Steps())
    with (cache / ".comfy-h3-image.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            send(error="其他 ComfyUI 实例正在使用 H3 Image MLX。请在该实例中先卸载。")
            return
        pipe = Pipeline(model, encoder, cache_dir=str(cache), keep_resident=True)
        if (pipe.model_path / "release.json").exists():
            raise RuntimeError("需要本机原始 BF16 检查点，请检查 H3-Image 路径。")
        for line in sys.stdin:
            req = json.loads(line)
            report = {}
            if req["action"] == "load":
                preload(pipe)
            elif req["action"] == "generate":
                report = generate(pipe, directory, req)
            elif req["action"] != "status":
                raise ValueError("未知模型操作")
            model = pipe.model
            send(pid=os.getpid(), blocks=len(model.blocks), block_bytes=model.block_bytes,
                 memory_now=memory_stats(), report=report)
        # EOF when an idle ComfyUI is closed without running atexit.
        shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        send(error=f"{type(exc).__name__}: {exc}")
