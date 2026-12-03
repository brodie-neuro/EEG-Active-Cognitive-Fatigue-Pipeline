import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


MODULE = Path(__file__).resolve().parents[1] / "eeg_pipeline" / "run_erp_ica_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("erp_ica_sensitivity", MODULE)
sensitivity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sensitivity)


class SensitivityTests(unittest.TestCase):
    def test_discover_only_erp_notch_derivatives_and_selected_blocks(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            wanted = root / "sub-demo" / "derivatives" / "erp_notch_raw"
            unwanted = root / "sub-demo" / "derivatives" / "notch_raw"
            wanted.mkdir(parents=True)
            unwanted.mkdir()
            accepted = wanted / "sub-demo_block1_notch-raw.fif"
            accepted.touch()
            (wanted / "sub-demo_block2_notch-raw.fif").touch()
            (unwanted / "sub-demo_block1_notch-raw.fif").touch()
            found = sensitivity.find_inputs(root, {1, 5}, {"sub-demo"})
            self.assertEqual(found, {("sub-demo", 1): accepted.resolve()})

    def test_duplicate_inputs_fail_instead_of_selecting_a_previous_run(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            for run in ("first", "second"):
                folder = root / run / "erp_notch_raw"
                folder.mkdir(parents=True)
                (folder / "sub-demo_block1_notch-raw.fif").touch()
            with self.assertRaisesRegex(ValueError, "More than one"):
                sensitivity.find_inputs(root, {1}, set())

    def test_versioned_runs_preserve_existing_files(self):
        with TemporaryDirectory() as root:
            first = sensitivity.make_run_dir(Path(root))
            saved = first / "p3b_features.csv"
            saved.write_text("saved results", encoding="utf-8")
            second = sensitivity.make_run_dir(Path(root))
            self.assertNotEqual(first, second)
            self.assertEqual(saved.read_text(encoding="utf-8"), "saved results")

    def test_only_eye_components_above_the_threshold_are_removed(self):
        labels = ["eye blink", "eye blink", "muscle artifact", "brain", "eye blink"]
        self.assertEqual(sensitivity.eye_exclusions(labels, [.85, .90, .91, .86, .99], .85), [1, 4])


if __name__ == "__main__":
    unittest.main()
