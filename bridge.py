"""Own exactly one cancellable MLX subprocess, never any MLX tensors in Comfy."""
import atexit
import ctypes
import json
import logging
import os
import platform
from pathlib import Path
import select
import subprocess
import tempfile
import threading
import time

import comfy.model_management as management
import comfy.utils
import numpy as np
import psutil
from PIL import Image
import torch
from server import PromptServer

from .settings import resolve_settings
GIB = 1024 ** 3
SLOTS = [f"image_{i}" for i in range(1, 17)]
log = logging.getLogger(__name__)


def uses_video(prompt):
    return isinstance(prompt, dict) and any(
        isinstance(node, dict) and node.get("class_type") == "H3cGenerate" for node in prompt.values()
    )


def host_footprint():
    # Darwin rusage_info_v0. RSS alone misses Metal allocations held by the video engine.
    usage = (ctypes.c_uint64 * 12)()
    proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if proc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return usage[9] / GIB


def check_memory(resident, refs, width, height):
    # Measured ~39 GiB cold and ~37 GiB retained. Reserve additional workspace for edits.
    need = (14 if resident else 50) + max(0, width * height / 2**20 - 4)
    for frame in refs:
        short, long = sorted(frame.shape[:2])
        if short < 1 or long / short > 200:
            raise ValueError("参考图尺寸无效或长宽比超过 200。")
        need += max(1, max(1024, min(2048, short)) ** 2 * long / short / 2**21)
    host = host_footprint()
    if host >= 16:
        raise MemoryError(f"ComfyUI 主进程已占用 {host:.1f} GiB，可能有其他大模型常驻。"
                          "请先检查并释放视频或其他模型，再运行 H3 Image。")
    available = psutil.virtual_memory().available / GIB
    if available < need:
        raise MemoryError(f"H3 Image 可用统一内存 {available:.1f} GiB，预计需预留 {need:.1f} GiB。"
                          "请先手动释放其他模型或减少参考图。")


def ordered_frames(references):
    frames = []
    for slot in SLOTS:
        batch = references.get(slot)
        if batch is None:
            continue
        if batch.ndim != 4 or batch.shape[-1] not in (3, 4) or not len(batch):
            raise ValueError(f"{slot} 需要 RGB 或 RGBA 格式的 ComfyUI IMAGE。")
        if len(frames) + len(batch) > 16:
            raise ValueError("H3 Image 最多支持 16 张参考图，批次内每张图分别计数。")
        frames.extend(batch)
    return frames


class Engine:
    def __init__(self):
        self.process = self.tmp = None
        self.lock = threading.Lock()
        self.video_pending = threading.Event()

    def before_prompt(self, data):
        # Never edit a queued graph or touch the video model. Release only our worker.
        if uses_video(data.get("prompt")):
            self.video_pending.set()
            if self.lock.acquire(blocking=False):
                try:
                    self.stop()
                finally:
                    self.lock.release()
        return data

    def start(self):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("H3 Image MLX requires native Apple silicon macOS (arm64).")
        paths = resolve_settings()
        cache = paths["cache"]
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.tmp = tempfile.TemporaryDirectory(prefix="comfy-job-", dir=cache)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=str(cache / "huggingface"),
                   MLX_ENABLE_TF32="0", MLX_CONV_WINOGRAD="0",
                   H3_MLX_MODEL_DIR=str(paths["model"]),
                   H3_MLX_ENCODER_DIR=str(paths["encoder"]),
                   H3_MLX_CACHE_DIR=str(cache))
        self.process = subprocess.Popen(
            [paths["python"], "-I", "-u", Path(__file__).absolute().with_name("worker.py"), str(os.getpid())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self.tmp.name, env=env,
            start_new_session=True, umask=0o077,
        )

    def stop(self):
        p = self.process
        if p is not None:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            p.stdin.close()
            p.stdout.close()
            self.process = None
            log.info("H3 Image MLX released PID %s (exit %s)", p.pid, p.returncode)
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None

    def request(self, req):
        p = self.process
        try:
            p.stdin.write((json.dumps(req) + "\n").encode())
            p.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("H3 Image MLX 子进程已退出，请检查内存后重试。") from exc
        total = 50 if req["action"] == "load" else 7
        bar = comfy.utils.ProgressBar(total)
        poll = select.poll()
        poll.register(p.stdout, select.POLLIN)
        pending = b""
        last = time.monotonic()
        while True:
            management.throw_exception_if_processing_interrupted()
            if time.monotonic() - last > 1800:
                raise TimeoutError("H3 Image MLX 已 30 分钟无进度，已停止本次推理。")
            if not poll.poll(200):
                continue
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("H3 Image MLX 子进程意外退出。请检查可用内存及本机引擎后重试。")
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                reply = json.loads(line)
                if "error" in reply:
                    raise RuntimeError("H3 Image MLX · " + reply["error"])
                if "progress" not in reply:
                    bar.update_absolute(total)
                    return reply
                bar.update_absolute(reply["progress"], reply["total"])
                last = time.monotonic()

    def run(self, action, *, keep=True, references=None, **params):
        with self.lock:
            self.video_pending.clear()
            try:
                if self.process is not None and self.process.poll() is not None:
                    self.stop()
                if action == "unload":
                    self.stop()
                    return None, {"pid": None}
                if action == "status" and self.process is None:
                    return None, {"pid": None}
                refs = []
                if action == "generate":
                    if not params["prompt"].strip():
                        raise ValueError("请填写 H3 Image 提示词。")
                    refs = ordered_frames(references or {})
                if action != "status":
                    check_memory(self.process is not None, refs, params.get("width", 0), params.get("height", 0))
                if self.process is None:
                    self.start()
                directory = Path(self.tmp.name)
                for i, frame in enumerate(refs):
                    management.throw_exception_if_processing_interrupted()
                    pixels = frame[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy()
                    Image.fromarray(np.rint(pixels.clip(0, 1) * 255).astype(np.uint8)).save(directory / f"ref{i}.png")
                reply = self.request(dict(action=action, count=len(refs), **params))
                result = None
                if action == "generate":
                    with Image.open(directory / "result.png") as image:
                        result = torch.from_numpy(np.array(image.convert("RGB"))).float().div_(255).unsqueeze(0)
                    for file in directory.iterdir():
                        file.unlink()
                management.throw_exception_if_processing_interrupted()
                running, waiting = PromptServer.instance.prompt_queue.get_current_queue_volatile()
                if not keep or self.video_pending.is_set() or any(uses_video(item[2]) for item in running + waiting):
                    self.stop()
                reply["retained"] = self.process is not None
                return result, reply
            except BaseException:
                # Comfy's interrupt inherits directly from BaseException.
                self.stop()
                raise


engine = Engine()
atexit.register(engine.stop)
