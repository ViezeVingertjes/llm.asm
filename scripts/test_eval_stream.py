"""Check streamed reductions against direct probability-space calculations."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import eval_quant as eq


class StreamTests(unittest.TestCase):
    def test_rejects_wrong_dump_sizes_before_loading_and_removes_file(self):
        for size in (0, 20, 25, 32):
            with self.subTest(size=size):
                dumps = []

                def engine(command, **kwargs):
                    path = Path(command[command.index("--dump-all-logits") + 1])
                    dumps.append(path)
                    path.write_bytes(bytes(size))

                with patch.object(eq.subprocess, "run", side_effect=engine), \
                        patch.object(eq.np, "fromfile", wraps=np.fromfile) as read:
                    with self.assertRaisesRegex(ValueError, f"bad.asmbin.*{size} bytes.*expected 24"):
                        eq.asm_logits("engine", "bad.asmbin", [0, 1], None, 3)
                    read.assert_not_called()
                self.assertFalse(dumps[0].exists())

    def test_log_softmax_limits_exponential_workspace(self):
        logits = np.random.default_rng(37).normal(size=(35, 513)).astype(np.float32)
        shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
        expected = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        with patch.object(eq.np, "exp", wraps=np.exp) as exponential:
            result = eq.log_softmax(logits)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(eq.log_softmax(logits[0]), expected[0])
        self.assertLessEqual(max(len(call.args[0]) for call in exponential.call_args_list), 16)

    def test_multiple_models_and_partial_tile(self):
        rng = np.random.default_rng(97)
        arrays = rng.normal(size=(6, 36, 7)).astype(np.float32)
        ids = np.arange(36) % 7
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "text"
            source.write_text("example")
            report = Path(td) / "out.json"
            models = list("abcde")
            argv = ["eval", "--bf16-dir", td, "--models", *models,
                    "--texts", str(source), "--json", str(report)]
            previous = []
            normalize = eq.log_softmax

            def track(x):
                self.assertEqual(x.shape, (35, 7))
                if len(previous) > 2:
                    self.assertIsNone(previous[-1]())
                result = normalize(x)
                previous.append(weakref.ref(result))
                return result

            def engine(binary, model, *args):
                return arrays[1 + models.index(model)]

            with patch("sys.argv", argv), patch.object(eq, "Bf16Ref") as ref, \
                    patch.object(eq, "tokenize", return_value=ids.tolist()), \
                    patch.object(eq, "asm_logits", side_effect=engine), \
                    patch.object(eq, "log_softmax", track), contextlib.redirect_stdout(io.StringIO()):
                instance = ref.return_value.__enter__.return_value
                instance.cfg = {"vocab_size": 7}
                instance.logits.return_value = arrays[0]
                eq.main()
            summary = json.loads(report.read_text())["summary"]

        probs = np.exp(arrays[:, :-1].astype(np.float64))
        probs /= probs.sum(axis=2, keepdims=True)
        for name, p in zip(["bf16-ref", *models], probs):
            got = summary[name]
            self.assertAlmostEqual(got["ppl"], np.exp(-np.log(p[np.arange(35), ids[1:]]).mean()))
            for key, base in zip(("ref", "first"), probs[:2]):
                self.assertAlmostEqual(got["kl_" + key], (base * np.log(base / p)).sum() / 35)
                self.assertAlmostEqual(got["top1_" + key], (p.argmax(1) == base.argmax(1)).mean())
