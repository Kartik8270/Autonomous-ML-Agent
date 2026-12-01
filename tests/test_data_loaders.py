import unittest

import numpy as np

from data.datasets import load_friedman1


class Friedman1LoaderTests(unittest.TestCase):
    def test_loader_returns_reproducible_documented_shape(self):
        first = load_friedman1()
        second = load_friedman1()

        self.assertEqual(first.data.shape, (2_000, 10))
        self.assertEqual(first.target.shape, (2_000,))
        np.testing.assert_array_equal(first.data, second.data)
        np.testing.assert_array_equal(first.target, second.target)


if __name__ == "__main__":
    unittest.main()
