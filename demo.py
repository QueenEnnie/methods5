"""Серии по 30 запусков для трёх методов, таблицы, рисунки и сборка report.md.
python demo.py
"""
import platform
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run import styblinski_tang, BOUNDS, F_STAR, X_STAR, format_run
from optimizer import optimize, optimize_abc, optimize_decomp

NAMES = {"hybrid": "Гибрид (ABC + декомпозиция)",
         "abc": "Только ABC",
         "decomp": "Только декомпозиция"}
FUNCS = {"hybrid": optimize, "abc": optimize_abc, "decomp": optimize_decomp}
SEEDS = range(1, 31)
THR = 1e-4
COLORS = {"hybrid": "tab:red", "abc": "tab:blue", "decomp": "tab:green"}


def series(fn):
    rows = []
    for s in SEEDS:
        t0 = time.perf_counter()
        r = fn(styblinski_tang, BOUNDS, max_nfe=10000, seed=s)
        dt = time.perf_counter() - t0
        rows.append(dict(seed=s, x=r["x"], f=r["f"], err=max(r["f"] - F_STAR, 0.0),
                         time=dt, nfe=r["nfe"], res=r))
    return rows


def table_runs(rows):
    out = ["| seed | x1* | x2* | f(x*) | Ошибка | Время, с | NFE |",
           "| :-- | :-- | :-- | :-- | :-- | :-- | :-- |"]
    for r in rows:
        out.append(f"| {r['seed']} | {r['x'][0]:.6f} | {r['x'][1]:.6f} | {r['f']:.6f} "
                   f"| {r['err']:.2e} | {r['time']:.4f} | {r['nfe']} |")
    return "\n".join(out)


def stats(rows):
    e = np.array([r["err"] for r in rows])
    f = np.array([r["f"] for r in rows])
    return {"Лучшее f(x)": f"{f.min():.6f}", "Худшее f(x)": f"{f.max():.6f}",
            "Средняя ошибка": f"{e.mean():.2e}", "Медианная ошибка": f"{np.median(e):.2e}",
            "Доля успешных запусков (ошибка < 1e-4)": f"{np.mean(e < THR):.0%}",
            "Среднее время, с": f"{np.mean([r['time'] for r in rows]):.4f}",
            "Среднее NFE": f"{np.mean([r['nfe'] for r in rows]):.0f}"}


def table_summary(allrows):
    st = {k: stats(v) for k, v in allrows.items()}
    keys = list(next(iter(st.values())).keys())
    out = ["| Метрика | " + " | ".join(NAMES[k] for k in allrows) + " |",
           "| :-- | " + " | ".join(":--" for _ in allrows) + " |"]
    for key in keys:
        out.append(f"| {key} | " + " | ".join(st[k][key] for k in allrows) + " |")
    return "\n".join(out)


def best_row(rows):
    return min(rows, key=lambda r: (r["err"], r["seed"]))


def fig_surface():
    g = np.linspace(-5, 5, 200)
    X, Y = np.meshgrid(g, g)
    Z = 0.5 * (X**4 - 16 * X**2 + 5 * X + Y**4 - 16 * Y**2 + 5 * Y)
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("f")
    ax.set_title("Поверхность")
    ax2 = fig.add_subplot(1, 2, 2)
    cs = ax2.contourf(X, Y, Z, levels=40, cmap="viridis")
    fig.colorbar(cs, ax=ax2)
    for a in (-2.903534, 2.746803):
        for b in (-2.903534, 2.746803):
            glob = a < 0 and b < 0
            ax2.plot(a, b, "*", ms=14 if glob else 9, color="red" if glob else "white",
                     mec="k")
    ax2.set_title("Линии уровня: красная звезда -- глобальный минимум,\n"
                  "белые -- три локальных")
    ax2.set_xlabel("x1"); ax2.set_ylabel("x2")
    fig.tight_layout(); fig.savefig("img/surface.png", dpi=130); plt.close(fig)


def fig_box(allrows):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    data = [[max(r["err"], 1e-16) for r in allrows[k]] for k in allrows]
    ax.boxplot(data, tick_labels=[NAMES[k].replace(" (", "\n(") for k in allrows])
    ax.axhline(THR, color="gray", ls="--", label="порог успеха 1e-4")
    ax.set_yscale("log"); ax.set_ylabel("ошибка f(x*) - f*  (1e-16 = ноль)")
    ax.set_title("Ошибки по 30 запускам"); ax.legend()
    fig.tight_layout(); fig.savefig("img/boxplot.png", dpi=130); plt.close(fig)


def fig_conv(allrows):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, rows in allrows.items():
        r = best_row(rows)["res"]
        h = np.maximum(np.array(r["history"]) - F_STAR, 1e-16)
        ax.plot(np.arange(1, len(h) + 1), h, color=COLORS[k], label=NAMES[k])
        if k == "hybrid":
            for i, sw in enumerate(r["switches"]):
                ax.axvline(sw, color=COLORS[k], ls="--", alpha=.7,
                           label="гибрид: смена координаты x1 -> x2" if i == 0 else None)
    ax.set_yscale("log"); ax.set_xlabel("число вычислений f (NFE)")
    ax.set_ylabel("лучшая ошибка"); ax.set_title("Сходимость (лучший запуск каждого метода)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("img/convergence.png", dpi=130); plt.close(fig)


def fig_contour(allrows):
    g = np.linspace(-5, 5, 300)
    X, Y = np.meshgrid(g, g)
    Z = 0.5 * (X**4 - 16 * X**2 + 5 * X + Y**4 - 16 * Y**2 + 5 * Y)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (k, rows) in zip(axes, allrows.items()):
        b = best_row(rows)
        sn = b["res"]["snapshots"]
        ax.contourf(X, Y, Z, levels=40, cmap="viridis")
        ax.scatter(*sn[0]["pop"].T, c="white", s=14, alpha=.8, label="начальная выборка")
        path = np.array([s["best"] for s in sn])
        ax.plot(path[:, 0], path[:, 1], "-o", color="orange", ms=3, lw=1.2,
                label="траектория лучшего решения")
        ax.plot(*b["x"], "r*", ms=15, mec="k", label="найденное решение")
        ax.plot(*X_STAR, "wx", ms=10, mew=2, label="глобальный минимум")
        ax.set_title(f"{NAMES[k]}\nseed={b['seed']}, NFE={b['nfe']}")
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout(); fig.savefig("img/contour.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    allrows = {k: series(FUNCS[k]) for k in FUNCS}
    fig_surface(); fig_box(allrows); fig_conv(allrows); fig_contour(allrows)

    t0 = time.perf_counter()
    r1 = optimize(styblinski_tang, BOUNDS, max_nfe=10000, seed=1)
    dt1 = time.perf_counter() - t0
    st = {k: stats(v) for k, v in allrows.items()}
    fails = [r["seed"] for r in allrows["decomp"] if r["err"] >= THR]
    comp = (f"{platform.system()} {platform.release()}, {platform.machine()}, "
            f"Python {sys.version.split()[0]}, numpy {np.__version__}")
    rep = {
        "{{COMPUTER}}": comp,
        "{{SINGLE_RUN}}": format_run(r1, dt1),
        "{{T_HYB}}": table_runs(allrows["hybrid"]),
        "{{T_ABC}}": table_runs(allrows["abc"]),
        "{{T_DEC}}": table_runs(allrows["decomp"]),
        "{{T_CMP}}": table_summary(allrows),
        "{{HYB_NFE}}": st["hybrid"]["Среднее NFE"],
        "{{ABC_NFE}}": st["abc"]["Среднее NFE"],
        "{{DEC_NFE}}": st["decomp"]["Среднее NFE"],
        "{{HYB_TIME}}": st["hybrid"]["Среднее время, с"],
        "{{ABC_TIME}}": st["abc"]["Среднее время, с"],
        "{{DEC_SUCC}}": st["decomp"]["Доля успешных запусков (ошибка < 1e-4)"],
        "{{DEC_FAILS}}": ", ".join(map(str, fails)) if fails else "нет",
        "{{N_FAILS}}": str(len(fails)),
        "{{BEST_SEED}}": str(best_row(allrows["hybrid"])["seed"]),
    }
    text = open("report_template.md", encoding="utf-8").read()
    for k, v in rep.items():
        text = text.replace(k, v)
    open("report.md", "w", encoding="utf-8").write(text)
    print(table_summary(allrows)); print("decomp failures:", fails)
