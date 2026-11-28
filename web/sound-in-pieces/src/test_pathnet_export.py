"""Verify the shipped browser decoder, including real half-precision weights."""
import copy
import unittest

import numpy as np

import pathnet_export as export


class DecoderExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = export.read_json(export.ROOT / "pathnet/decoder.json")
        cls.reference = export.read_json(export.ROOT / "pathnet/reference.json")
        cls.payload = export.export_payload(cls.decoder, cls.reference)

    def test_committed_browser_payload_is_exact_and_quantization_is_bounded(self):
        self.assertEqual(export.OUTPUT.read_text(encoding="utf-8"), export.serialize(self.payload))
        result = export.validate_payload(self.decoder, self.reference, self.payload)
        self.assertEqual(result["samples"], 67)
        self.assertEqual(result["control_points"], 96)
        self.assertLess(result["maximum_error"], result["limit"])

    def test_half_codec_rejects_nonfinite_and_malformed_weights(self):
        a = np.array([-.5, 0, .125, 1], dtype=np.float32)
        np.testing.assert_array_equal(export.decode_half(export.encode_half(a), (4,)), a)
        for value in (float("nan"), float("inf"), 1e9):
            with self.assertRaises(ValueError):
                export.encode_half([value])
        with self.assertRaises(ValueError):
            export.decode_half(export.encode_half(a), (3,))

    def test_wrong_dimensions_and_corrupted_browser_weights_are_rejected(self):
        payload = copy.deepcopy(self.payload)
        payload["layers"][0]["i"] += 1
        with self.assertRaisesRegex(ValueError, "dimensions"):
            export.validate_payload(self.decoder, self.reference, payload)
        payload = copy.deepcopy(self.payload)
        last = payload["layers"][-1]
        last["b"] = export.encode_half(np.full(last["o"], 2.0))
        with self.assertRaisesRegex(ValueError, "quantization error"):
            export.validate_payload(self.decoder, self.reference, payload)

    def test_reference_must_have_one_xy_pair_per_control_point(self):
        reference = {**self.reference, "logo_control_points": self.reference["logo_control_points"][:-1]}
        with self.assertRaisesRegex(ValueError, "Logo reference"):
            export.export_payload(self.decoder, reference)


if __name__ == "__main__":
    unittest.main()
