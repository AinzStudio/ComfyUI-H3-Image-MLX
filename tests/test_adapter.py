"""Non-inference unit tests: no model access, live service, or process launch."""
import ast
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_h3_adapter_test"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
settings = importlib.import_module(PACKAGE + ".settings")


def create_layout(root):
    root = Path(root)
    interpreter = root / "python-env" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    model = root / "original-image"
    encoder = root / "original-encoder"
    for f in (model / "pdd_config.json", model / "transformer/config.json",
              model / "vae/config.json", encoder / "config.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
    values = dict(python="python-env/bin/python", model="original-image",
                  encoder="original-encoder", cache="local-cache")
    config = root / "local.json"
    config.write_text(json.dumps(values))
    return config, values, interpreter


class ConfigTests(unittest.TestCase):
    def test_relative_paths_and_venv_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            config, _, interpreter = create_layout(d)
            p = settings.resolve_settings({}, config)
            self.assertEqual(p["python"], interpreter)
            self.assertTrue(p["python"].is_symlink())
            self.assertEqual(p["model"], Path(d) / "original-image")
            self.assertEqual(p["cache"], Path(d) / "local-cache")

    def test_environment_override(self):
        with tempfile.TemporaryDirectory() as d:
            config, _, _ = create_layout(d)
            p = settings.resolve_settings({"H3_MLX_CACHE_DIR": "cache-override"}, config)
            self.assertEqual(p["cache"], Path(d) / "cache-override")
            p = settings.resolve_settings({"H3_MLX_CONFIG": str(config)})
            self.assertEqual(p["cache"], Path(d) / "local-cache")

    def test_no_implicit_missing_path(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                settings.resolve_settings({}, Path(d) / "missing.json")
            p = Path(d) / "config.json"
            p.write_text("{}")
            with self.assertRaisesRegex(ValueError, "H3_MLX_PYTHON"):
                settings.resolve_settings({}, p)

    def test_malformed_config(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            for value in ("{", "[]", '{"typo":""}'):
                config.write_text(value)
                with self.assertRaises(ValueError):
                    settings.resolve_settings({}, config)

    def test_missing_checkpoint_component(self):
        with tempfile.TemporaryDirectory() as d:
            config, _, _ = create_layout(d)
            (Path(d) / "original-image/vae/config.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
                settings.resolve_settings({}, config)

    def test_reject_release_bundle_and_model_cache(self):
        with tempfile.TemporaryDirectory() as d:
            config, values, _ = create_layout(d)
            release = Path(d) / "original-image/release.json"
            release.write_text("{}")
            with self.assertRaisesRegex(ValueError, "original BF16"):
                settings.resolve_settings({}, config)
            release.unlink()
            values["cache"] = "original-image/cache"
            config.write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, "outside"):
                settings.resolve_settings({}, config)
            # Also reject an indirect symlink into a checkpoint directory.
            (Path(d) / "alias").symlink_to(Path(d) / "original-encoder", target_is_directory=True)
            values["cache"] = "alias/refs"
            config.write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, "outside"):
                settings.resolve_settings({}, config)


def import_bridge():
    # Stub ComfyUI + tensor/image modules for control-path-only tests. No
    # heavyweight imports, initialization, or real worker spawn.
    names = ("comfy", "comfy.model_management", "comfy.utils", "numpy",
             "psutil", "PIL", "torch", "server")
    modules = {n: types.ModuleType(n) for n in names}
    modules["comfy"].__path__ = []
    modules["comfy"].model_management = modules["comfy.model_management"]
    modules["comfy"].utils = modules["comfy.utils"]
    modules["psutil"].virtual_memory = Mock(return_value=types.SimpleNamespace(available=100 * 1024**3))
    modules["PIL"].Image = Mock()
    modules["server"].PromptServer = Mock()
    with patch.dict(sys.modules, modules):
        return importlib.import_module(PACKAGE + ".bridge")


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = import_bridge()

    def test_memory_guard_cold_warm_and_host(self):
        b = self.b
        with patch.object(b, "host_footprint", return_value=1), patch.object(
            b.psutil, "virtual_memory", return_value=types.SimpleNamespace(available=42*b.GIB)):
            with self.assertRaises(MemoryError):
                b.check_memory(False, [], 1024, 1024)
            b.check_memory(True, [], 1024, 1024)
        with patch.object(b, "host_footprint", return_value=17):
            with self.assertRaises(MemoryError):
                b.check_memory(False, [], 1024, 1024)

    def test_reference_order_and_limit(self):
        b = self.b
        class Batch(list):
            shape = (1, 5, 5, 3)
            ndim = 4
        self.assertEqual(b.ordered_frames({"image_10": Batch([10]), "image_2": Batch([2]), "image_1": Batch([1,1])}), [1,1,2,10])
        self.assertEqual(len(b.ordered_frames({"image_1": Batch(range(16))})), 16)
        with self.assertRaises(ValueError):
            b.ordered_frames({"image_1": Batch(range(17))})

    def test_video_only_prompt_hook(self):
        b = self.b
        engine = b.Engine()
        with patch.object(engine, "stop") as stop:
            self.assertEqual(engine.before_prompt({"prompt": {"7": {"class_type":"SaveImage"}}})["prompt"]["7"]["class_type"], "SaveImage")
            stop.assert_not_called()
            graph = {"prompt":{"7":{"class_type":"H3cGenerate"}}}
            self.assertIs(engine.before_prompt(graph), graph)
            stop.assert_called_once()

    def test_start_forwards_resolved_config_not_private_paths(self):
        b = self.b
        engine = b.Engine()
        with tempfile.TemporaryDirectory() as d:
            config, _, interpreter = create_layout(d)
            p = settings.resolve_settings({}, config)
            # Worker spawn mocked. Only temp directory is actually created.
            with patch.object(b.platform, "system", return_value="Darwin"), patch.object(
                b.platform, "machine", return_value="arm64"), patch.object(
                b, "resolve_settings", return_value=p), patch.object(
                b.subprocess, "Popen", return_value=Mock()) as popen:
                engine.start()
                args, kwargs = popen.call_args
                self.assertEqual(args[0][0], interpreter)
                self.assertEqual(args[0][1:3], ["-I", "-u"])
                self.assertEqual(kwargs["env"]["H3_MLX_MODEL_DIR"], str(p["model"]))
                self.assertEqual(kwargs["env"]["H3_MLX_ENCODER_DIR"], str(p["encoder"]))
                self.assertEqual(kwargs["env"]["H3_MLX_CACHE_DIR"], str(p["cache"]))
                self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
                self.assertEqual(kwargs["env"]["TRANSFORMERS_OFFLINE"], "1")
                self.assertEqual(kwargs["env"]["MLX_ENABLE_TF32"], "0")
                self.assertEqual(kwargs["env"]["MLX_CONV_WINOGRAD"], "0")
                self.assertEqual(Path(kwargs["cwd"]).parent, p["cache"])
                engine.tmp.cleanup()
                engine.tmp = engine.process = None


class WorkflowsTests(unittest.TestCase):
    def test_examples(self):
        expected = {
            "01-text-to-image.json": 0,
            "02-single-image-edit.json": 1,
            "03-two-image-edit.json": 2,
            "04-model-management.json": 0,
        }
        self.assertEqual({x.name for x in (ROOT/"examples").glob("*.json")}, set(expected))
        ids = set()
        for name, references in expected.items():
            j = json.loads((ROOT/"examples"/name).read_text())
            self.assertEqual(j["version"], 0.4)
            self.assertNotIn(j["id"], ids)
            ids.add(j["id"])
            nodes = {n["id"]:n for n in j["nodes"]}
            self.assertEqual(len(nodes), len(j["nodes"]))
            self.assertEqual(sum(n["type"]=="LoadImage" for n in nodes.values()), references)
            seen = set()
            for link in j["links"]:
                i, origin, slot, target, target_slot, typ = link
                self.assertNotIn(i, seen); seen.add(i)
                self.assertIn(i, nodes[origin]["outputs"][slot]["links"])
                self.assertEqual(nodes[target]["inputs"][target_slot]["link"],i)
                self.assertEqual(nodes[origin]["outputs"][slot]["type"], typ)
                self.assertIn(nodes[target]["inputs"][target_slot]["type"], (typ, "*"))
            for node in j["nodes"]:
                w = node.get("widgets_values_named", {})
                if node["type"]=="H3ImageMLX":
                    self.assertEqual(node["widgets_values"],
                                     [w["prompt"],w["width"],w["height"],w["seed"],"fixed",w["keep_resident"]])
                    self.assertFalse(w["keep_resident"])
                    self.assertEqual(w["width"]%32,0); self.assertEqual(w["height"]%32,0)
                elif node["type"]=="LoadImage":
                    self.assertEqual(node["widgets_values"][0],w["image"])
                    self.assertTrue((ROOT/"examples"/"fixtures"/w["image"]).is_file())
                    self.assertEqual(Path(w["image"]).name,w["image"])
            self.assertEqual(j["extra"]["linearMode"], name != "04-model-management.json")
            for row in j["extra"]["linearData"]["inputs"]:
                self.assertTrue(row[0].startswith(j["id"]+":"))
            for out in j["extra"]["linearData"]["outputs"]:
                self.assertIn(int(out), nodes)

    def test_syntax(self):
        for p in ROOT.glob("*.py"):
            ast.parse(p.read_text())


if __name__ == "__main__":
    unittest.main()
