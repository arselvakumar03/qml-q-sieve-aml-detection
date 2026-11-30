from __future__ import annotations

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_linear_svm(c: float = 1.0):
    return make_pipeline(StandardScaler(), SVC(C=c, kernel="linear"))


def make_rbf_svm(c: float = 1.0, gamma: str | float = "scale"):
    return make_pipeline(
        StandardScaler(), SVC(C=c, kernel="rbf", gamma=gamma)
    )


def make_polynomial_svm(c: float = 1.0, degree: int = 3):
    return make_pipeline(
        StandardScaler(),
        SVC(C=c, kernel="poly", degree=degree),
    )


def make_precomputed_svm(c: float = 1.0):
    return SVC(C=c, kernel="precomputed")

