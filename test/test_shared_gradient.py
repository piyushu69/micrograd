"""Run from the repository root with python -m unittest test.test_shared_gradient."""
from unittest import TestCase

from micrograd.engine import Value


def polynomial(x):
    return x * x + x


def centered_difference(x, h):
    return (polynomial(x + h) - polynomial(x - h)) / (2 * h)


class SharedInputGradient(TestCase):
    def test_all_three_paths_accumulate(self):
        for point in (-2.0, -0.5, 0.0, 3.0):
            with self.subTest(x=point):
                x = Value(point)
                polynomial(x).backward()
                self.assertEqual(x.grad, 2 * point + 1)
                self.assertAlmostEqual(x.grad, centered_difference(point, 1e-5), delta=1e-8)

    def test_unrepresentable_step_loses_the_gradient(self):
        # At 3.0 both perturbed inputs round back to 3.0 in binary64.
        self.assertEqual(3.0 + 1e-20, 3.0 - 1e-20)
        self.assertEqual(centered_difference(3.0, 1e-20), 0.0)
