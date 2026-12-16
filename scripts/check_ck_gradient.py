"""Regression tests for the two-sided, centered CK training objective."""
import numpy as np
from check_ck_sigreg import CK_RIDGE, ck_diagnostic, ck_loss_grad


def check(triple):
    loss, *grad = ck_loss_grad(*triple)
    centered = [x - x.mean(axis=0) for x in triple]
    left, middle, right = centered
    n, d = left.shape
    # Independent augmented least squares, including the ridge rows.
    X = np.vstack([left, right, np.sqrt(2*n*CK_RIDGE) * np.eye(d)])
    Y = np.vstack([middle, middle, np.zeros((d, d))])
    weights = np.linalg.lstsq(X, Y, rcond=None)[0]
    expected = ((left*right).sum() + np.square(X @ weights - Y).sum()/2
                - np.square(middle).sum()) / n
    np.testing.assert_allclose(loss, expected, atol=1e-11)
    np.testing.assert_allclose(loss - ck_diagnostic(*triple),
                               CK_RIDGE * np.square(weights).sum(), atol=1e-12)
    for block, g in zip(triple, grad):
        for index in np.ndindex(block.shape):
            original = block[index]
            step = 1e-7
            block[index] = original + step
            plus = ck_loss_grad(*triple)[0]
            block[index] = original - step
            minus = ck_loss_grad(*triple)[0]
            block[index] = original
            np.testing.assert_allclose(g[index], (plus-minus)/(2*step),
                                       rtol=2e-6, atol=1e-7)


if __name__ == "__main__":
    x = np.array([[-1.], [1.]])
    check([0.02*x, x, 0.02*x])
    check(list(np.random.default_rng(0).normal(size=(3, 7, 4))))
    assert ck_loss_grad(x, x, -x)[0] == -1
    print("CK ridge objective, gradient and negative batch checks passed.")
