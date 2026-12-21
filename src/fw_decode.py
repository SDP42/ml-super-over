"""Frank-Wolfe macro-F1 decoding (Narasimhan, Ramaswamy, Saha, ICML 2015), label-free on test probabilities.
Warm-started from the label-free class weights; uses the full confusion-matrix gradient of macro-F1.
On 2025 (test-like, honest half-splits) it beat weighted argmax on 10 of 10 fresh splits (+0.0014; #92)."""
import numpy as np

K = 7
E7 = np.eye(K)


def grad(C):
    r, c, d = C.sum(1), C.sum(0), np.diag(C)
    den = np.maximum(r + c, 1e-12)
    G = np.zeros((K, K))
    G -= (2 * d / den**2)[:, None]
    G -= (2 * d / den**2)[None, :]
    G[np.diag_indices(K)] += 2 / den
    return G / K


def fw(P, w0, iters=60):
    S = E7[(np.log(P) + w0).argmax(1)]
    for t in range(1, iters + 1):
        new = (P @ grad(P.T @ S / len(P))).argmax(1)
        S = (1 - 2 / (t + 2)) * S + (2 / (t + 2)) * E7[new]
    return S.argmax(1)
