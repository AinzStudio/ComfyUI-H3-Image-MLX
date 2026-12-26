"""ComfyUI-H3-Image-MLX V0.1 · local BF16 adapter."""
import logging

from comfy_api.latest import ComfyExtension, io
from server import PromptServer

from .bridge import SLOTS, engine

CATEGORY = "H3 Image/MLX"
ACTIONS = {"查看状态": "status", "预加载": "load", "卸载": "unload"}


class H3ImageMLX(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ImageMLX", display_name="H3 Image MLX · 生图与编辑", category=CATEGORY,
            description="原版 BF16 · 6 步 PDD。无参考图时文生图，接入后按插槽及批次顺序编辑，最多 16 张。",
            inputs=[
                io.String.Input("prompt", display_name="提示词", multiline=True, default="", dynamic_prompts=False,
                                placeholder="描述画面，或说明如何编辑 Picture 1、Picture 2…"),
                io.Int.Input("width", display_name="宽度", default=2048, min=32, max=4096, step=32),
                io.Int.Input("height", display_name="高度", default=2048, min=32, max=4096, step=32),
                io.Int.Input("seed", display_name="种子", default=731, min=0, max=2**53-1, control_after_generate=True),
                io.Boolean.Input("keep_resident", display_name="生成后常驻", default=True,
                                 tooltip="关闭后会在返回图像前释放模型。接 H3 Metal 视频时自动释放。"),
                io.Autogrow.Input("references", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("image"), names=SLOTS, min=0)),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # The worker state may have changed since a previous identical prompt.
        return float("nan")

    @classmethod
    def execute(cls, prompt, width, height, seed, keep_resident, references=None):
        image, info = engine.run("generate", keep=keep_resident,
                                 references=references, prompt=prompt, width=width, height=height, seed=seed)
        report = info["report"]
        logging.info("H3 Image MLX PID %s · %d blocks · %d loads · %.2fs · %.2f GiB peak · retained=%s",
                     info["pid"], info["blocks"], report["dit_metrics"]["block_loads"],
                     report["timings"]["total_s"], report["memory"]["peak_gb"], info["retained"])
        return io.NodeOutput(image, ui={"h3_mlx": [info]})


class H3ImageMLXManage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ImageMLXManage", display_name="H3 Image MLX · 模型管理", category=CATEGORY,
            description="单独运行。预加载 50 个 DiT 主块，编码器及 VAE 按原引擎策略加载。仅管理本实例的图像模型。",
            inputs=[io.Combo.Input("action", display_name="操作", options=list(ACTIONS))],
            outputs=[io.String.Output(display_name="状态")], is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, action):
        _, info = engine.run(ACTIONS[action])
        if not info["pid"] or not info["retained"]:
            text = "H3 Image MLX · 本实例未常驻"
        else:
            text = (f"H3 Image MLX · BF16 · PID {info['pid']}\n"
                    f"常驻 {info['blocks']} 个 DiT 主块 · 进程占用 {info['memory_now']['process_physical_gb']:.2f} GiB")
        logging.info(text)
        return io.NodeOutput(text, ui={"h3_mlx": [info]})


class H3ImageExtension(ComfyExtension):
    async def on_load(self):
        PromptServer.instance.add_on_prompt_handler(engine.before_prompt)

    async def get_node_list(self):
        return [H3ImageMLX, H3ImageMLXManage]


async def comfy_entrypoint():
    return H3ImageExtension()
