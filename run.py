import time
import numpy as np
from optimizer import optimize

BOUNDS = [(-5.0, 5.0), (-5.0, 5.0)]


def styblinski_tang(x):
    x = np.asarray(x, dtype=float)
    return float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))


def _coord_minimum():
    """Корень 4t^3 - 32t + 5 = 0 (метод Ньютона) -- глобальный минимум по координате."""
    t = -2.9
    for _ in range(60):
        t -= (4 * t ** 3 - 32 * t + 5) / (12 * t ** 2 - 32)
    return t


X_STAR = np.array([_coord_minimum()] * 2)
F_STAR = styblinski_tang(X_STAR)


SEED = 1
MAX_NFE = 10000


def format_run(res, dt):
    err = max(res["f"] - F_STAR, 0.0)
    return (f"x* = ({res['x'][0]:.6f}, {res['x'][1]:.6f})\n"
            f"f(x*) = {res['f']:.8f}\n"
            f"ошибка = {err:.2e}\n"
            f"NFE = {res['nfe']}\n"
            f"время = {dt:.4f} с")


if __name__ == "__main__":
    t0 = time.perf_counter()
    result = optimize(styblinski_tang, BOUNDS, max_nfe=MAX_NFE, seed=SEED)
    elapsed = time.perf_counter() - t0
    print(format_run(result, elapsed))
