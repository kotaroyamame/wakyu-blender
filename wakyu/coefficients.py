"""共通和弓の計算をBlenderのドライバー用に展開。姿勢や人形は参照しない。"""

from pathlib import Path

import numpy as np
from numpy.linalg import norm

from .profile import Wakyu


def compress(data, kind, output):
    bow = Wakyu(kind, data)
    samples = (
        np.array([143.0, 565.0, 987.0]) if kind == "v22" else np.arange(194.0, 988.0)
    )
    base = bow.evaluate(bow.minimum).mesh
    # 元絵の全頂点について、残差の最大点をもとに独立成分を選ぶ。
    x = np.empty((len(samples), base.size), dtype="d")
    markers = []
    for i, d in enumerate(samples):
        p = bow.evaluate(d)
        x[i] = (p.mesh - base).ravel()
        markers.append(np.stack([p.nock, p.top, p.bottom]))
        if kind == "kyudo233":
            assert np.max(abs(p.cords - bow.lengths)) < 0.000001
            assert (
                np.max(abs(norm(np.diff(p.arc, axis=0), axis=1) - bow.ds)) < 0.0000001
            )
    modes = []
    values = []
    for _ in range(40):
        mag = abs(x).max(axis=1)
        if max(mag) < 0.00032:
            break
        m = x[mag.argmax()].copy()
        m /= norm(m)
        coeff = np.einsum("ij,j->i", x, m)
        x -= coeff[:, None] * m[None, :]
        scale = np.max(abs(coeff))
        modes.append((m * scale).reshape(base.shape))
        values.append(coeff / scale)
    assert abs(x).max() < 0.00032, abs(x).max()
    basis = np.stack(modes)
    weights = np.stack(values, axis=1)
    print(
        kind,
        len(samples),
        "引き尺",
        len(basis),
        "成分",
        abs(x).max(),
        "mm未満",
        flush=True,
    )
    with Path(output).open("xb") as fp:
        np.savez_compressed(
            fp,
            kind=kind,
            samples=samples,
            base=base,
            markers=markers,
            basis=basis,
            weights=weights,
        )
