# Three paths to one gradient

For f(x) = x × x + x, the same input participates in both sides of the product and the final addition. At x = 3 the three contributions are 3, 3 and 1. Backpropagation must accumulate all three.

Run `python -m unittest test.test_shared_gradient` from the repository root. The [two tests](test/test_shared_gradient.py) passed on CPython 3.11.18 using this fork’s unchanged micrograd engine. The checks also cover negative inputs, zero and the stationary point at −0.5.

| Method at x = 3 | Gradient |
| --- | ---: |
| Analytic derivative 2x + 1 | 7 |
| micrograd backward pass | 7 |
| Centered difference, h = 1e-5 | 7.000000000001449 |
| Centered difference, h = 1e-20 | 0 |

The last result exposes a limitation of the numerical check. Both 3 + h and 3 − h round to the same floating-point value, so the numerator vanishes. Check that the perturbed inputs differ before treating a discrepancy as an engine bug.

Independent exercise on [karpathy/micrograd](https://github.com/karpathy/micrograd), prepared and tested with Codex assistance. Separate from the iterator fix in PR #138.
