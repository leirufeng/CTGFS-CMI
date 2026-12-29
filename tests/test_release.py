"""Fast CPU checks on the packaged benchmark. No neural training required."""
import unittest

import numpy as np

from circpu import experiments_historical_stacking as historical
from circpu import experiments_snapshot_stacking as stacking
from circpu.data import load_fold
from circpu.experiments_ablation import split_validation
from codes.data import load_fold as compatibility_load_fold
from predict_10d import DATASETS, FEATURES, ROOT, load_metadata, read_json, stacking_probability
from train_10d import VARIANT


class ReleaseTests(unittest.TestCase):
    def test_package_and_historical_inputs(self):
        self.assertIs(load_fold, compatibility_load_fold)
        settings, inputs, _ = historical.historical_arguments()
        self.assertEqual(len(inputs), 99)
        self.assertEqual(settings["ensemble_size"], 5)
        self.assertTrue(settings["stack_validation"])

    def test_shared_models_and_disjoint_indices(self):
        for ds in DATASETS:
            seen = set()
            for fold in range(1, 6):
                with self.subTest(dataset=ds, fold=fold):
                    folder = ROOT / "models" / ds / f"fold{fold}"
                    meta = load_metadata(folder, ds, fold)
                    self.assertEqual(meta["validation_role"], "model_selection_and_stacker_fit")
                    params = read_json(folder / "stacker_10d.json")
                    with np.load(folder / "predictions.npz") as data:
                        selected, fitted = split_validation(data["validation_labels"], 1042 + fold - 1)
                        np.testing.assert_array_equal(
                            np.sort(np.r_[selected, fitted]), np.arange(len(data["validation_labels"]))
                        )
                        for idx in (selected, fitted):
                            self.assertEqual(set(data["validation_labels"][idx]), {0, 1})
                        pairs = set(map(tuple, data["test_pairs"]))
                        self.assertEqual(len(pairs), len(data["test_pairs"]))
                        self.assertTrue(seen.isdisjoint(pairs))
                        self.assertTrue(pairs.isdisjoint(map(tuple, data["validation_pairs"])))
                        seen.update(pairs)
                        for part in ("validation", "test"):
                            p = data[f"snapshot_{part}_probabilities"]
                            z = data[f"{part}_structure"]
                            scores = stacking_probability(p, z, params)
                            np.testing.assert_allclose(scores, data[f"stacking_10d_{part}_probabilities"],
                                                       rtol=0, atol=1e-12)

    def test_identical_ten_features_and_order_guard(self):
        p = np.linspace(0., 1., 35).reshape(5, 7)
        z = np.arange(35).reshape(7, 5)
        a, fields = historical.meta_features(p, z, VARIANT)
        b, other = stacking.make_meta(p, z, VARIANT)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, 5:], z)
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(fields, FEATURES)
        self.assertEqual(other, FEATURES)
        with self.assertRaises(ValueError):
            stacking_probability(p, z, {"feature_order": FEATURES[::-1]})

    def test_mislabeled_fold_fails_before_inference(self):
        with self.assertRaises(ValueError):
            load_metadata(ROOT / "models" / DATASETS[0] / "fold1", DATASETS[0], 2)


if __name__ == "__main__":
    unittest.main()
