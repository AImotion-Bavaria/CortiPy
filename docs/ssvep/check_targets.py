"""Synthetic checks for the optional SSVEP frequency example."""
import unittest

import sstim

from ssvep_targets import target_rates


def layout(second=12.0, upper=12.0):
    """Build two visual targets without opening a device."""
    spec = sstim.Stimulus("https://example.org/layout/", label="Test")
    for label, low, high in (("A", 8.0, 8.0), ("B", second, upper)):
        spec.channel(
            label,
            signal=spec.signal(hz_min=low, hz_max=high, shape="sine"),
            modality="visual",
            medium="visual-light",
            placement="eyes",
            parameter="luminance",
            mechanism="direct-presentation",
        )
    return spec.graph()


class AnalysisOrder(unittest.TestCase):
    def test_primary_first(self):
        self.assertEqual(target_rates(layout(), ["B", "A"]), [12, 8])

    def test_ambiguous_labels(self):
        for labels in (["A", "A"], ["A"], ["B", "C"]):
            with self.assertRaises(ValueError):
                target_rates(layout(), labels)

    def test_ambiguous_frequencies(self):
        for graph in (layout(8, 8), layout(10, 12)):
            with self.assertRaises(ValueError):
                target_rates(graph, ["A", "B"])


if __name__ == "__main__":
    unittest.main()
