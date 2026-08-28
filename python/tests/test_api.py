import tempfile
import unittest
from pathlib import Path

import spacemit_file2md as file2md


class File2MDPythonApiTest(unittest.TestCase):
    def test_types_and_defaults(self):
        config = file2md.File2MDConfig.preset("cpu")
        self.assertEqual(config.provider, file2md.File2MDProvider.CPU)
        options = file2md.ConvertOptions()
        self.assertEqual(options.method, file2md.ParseMethod.AUTO)
        self.assertTrue(options.formula)

    def test_engine_lifecycle(self):
        config = file2md.File2MDConfig.preset("cpu")
        config.model_dir = "/not-required-for-direct-inputs"
        engine = file2md.File2MDEngine(config)
        self.assertTrue(engine.is_initialized())
        self.assertFalse(engine.are_models_ready())
        states = engine.get_model_states()
        self.assertEqual(len(states), 7)
        self.assertTrue(all(state.status == "unloaded" for state in states))
        engine.shutdown()
        self.assertFalse(engine.is_initialized())

    def test_direct_conversion_events(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.txt"
            source.write_text("event paragraph\n", encoding="utf-8")
            config = file2md.File2MDConfig.preset("cpu")
            config.model_dir = "/not-required-for-direct-inputs"
            config.output_dir = str(Path(directory) / "output")
            engine = file2md.File2MDEngine(config)
            callback = file2md.File2MDCallback()
            progress = []
            logs = []
            callback.on_progress(lambda event: progress.append(event))
            callback.on_log(lambda event: logs.append(event))
            engine.set_callback(callback)
            result = engine.convert(str(source))
            self.assertTrue(result.success)
            self.assertEqual(
                [event.stage for event in progress],
                ["input", "direct_read", "direct_read", "markdown", "markdown",
                 "artifacts", "artifacts"],
            )
            percentages = [event.percentage for event in progress]
            self.assertEqual(percentages, sorted(percentages))
            self.assertEqual(percentages[-1], 100.0)
            self.assertTrue(logs)
            engine.shutdown()


if __name__ == "__main__":
    unittest.main()
