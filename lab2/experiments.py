# Эксперименты, таблицы и графики для ЛР 2.

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import mpmath as mp
import numpy as np
import pandas as pd

from methods import (
    PHI,
    brent_search,
    build_fib_numbers,
    dichotomy,
    fibonacci_search,
    golden_section,
    grid_search,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    }
)

C_PARAM = 0.37
R_PARAM = 0.4


# Тестовые функции задания 4 на [-2, 2]
def f0(x):
    return 1.0


def f_boundary(x):
    return (x - 2.0) ** 2


def f1(x):
    return x


def f2(x):
    return -x


def f3(x):
    return (x - C_PARAM) ** 2


def f4(x):
    return abs(x - C_PARAM)


def f5(x):
    return (x - C_PARAM) ** 4


def f6(x):
    val = max(abs(x - C_PARAM) - R_PARAM, 0.0)
    return val * val


def g_nonunimodal(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


# Эталоны (f_star, функция вычисления расстояния E_x до X_star)
FUNCTIONS_META = {
    "f1": {"fn": f1, "label": "x", "f_star": -2.0, "dist_x": lambda x: abs(x - (-2.0))},
    "f2": {"fn": f2, "label": "-x", "f_star": -2.0, "dist_x": lambda x: abs(x - 2.0)},
    "f3": {"fn": f3, "label": "(x-0.37)^2", "f_star": 0.0, "dist_x": lambda x: abs(x - C_PARAM)},
    "f4": {"fn": f4, "label": "|x-0.37|", "f_star": 0.0, "dist_x": lambda x: abs(x - C_PARAM)},
    "f5": {"fn": f5, "label": "(x-0.37)^4", "f_star": 0.0, "dist_x": lambda x: abs(x - C_PARAM)},
    "f6": {
        "fn": f6,
        "label": "(max(|x-0.37|-0.4,0))^2",
        "f_star": 0.0,
        "dist_x": lambda x: max(abs(x - C_PARAM) - R_PARAM, 0.0),
    },
}

SPECIAL_META = {
    "f0": {"fn": f0, "label": "1", "f_star": 1.0, "dist_x": lambda x: 0.0},
    "f_bd": {"fn": f_boundary, "label": "(x-2)^2", "f_star": 0.0, "dist_x": lambda x: abs(x - 2.0)},
}


def eval_errors(res, meta):
    if res["x_hat"] is None:
        return None, None
    ex = meta["dist_x"](res["x_hat"])
    ef = res["f_hat"] - meta["f_star"]
    return ex, ef


def run_task3():
    """Задание 3: динамика L_k и r_k = L_{k+1}/L_k на f(x)=(x-0.37)^2, [-2, 2]."""
    a, b = -2.0, 2.0
    eps_x = 1e-4
    # Для дихотомии берем delta = eps_x (чтобы на последних шагах был хорошо виден рост r_k к 1)
    # и дополнительно сравниваем с delta = 0.2 * eps_x
    res_dich_1 = dichotomy(f3, a, b, eps_x=eps_x, delta=eps_x)
    res_dich_2 = dichotomy(f3, a, b, eps_x=eps_x, delta=0.2 * eps_x)
    res_gold = golden_section(f3, a, b, eps_x=eps_x)
    res_fib = fibonacci_search(f3, a, b, eps_x=eps_x)

    def extract_series(res):
        Ls = [res["history"][0]["L"]] + [h["L_new"] for h in res["history"]]
        rs = [h["L_new"] / h["L"] for h in res["history"]]
        return Ls, rs

    L_d1, r_d1 = extract_series(res_dich_1)
    L_d2, r_d2 = extract_series(res_dich_2)
    L_g, r_g = extract_series(res_gold)
    L_f, r_f = extract_series(res_fib)

    # Аналитические сравнения
    L0 = b - a
    # Дихотомия: L_k = delta + (L0 - delta) / 2^k
    max_err_d1 = max(abs(L_d1[k] - (eps_x + (L0 - eps_x) / (2**k))) for k in range(len(L_d1)))
    # Золотое сечение: L_k = L0 * phi^k
    max_err_g = max(abs(L_g[k] - L0 * (PHI**k)) for k in range(len(L_g)))
    # Фибоначчи: L_k = L0 * F_{n-k} / F_n (для k <= n-2), на последнем шаге +eta
    fib_n = res_fib["fib_n"]
    fibs = build_fib_numbers(L0 / (2.0 * eps_x))
    max_err_f_body = max(
        abs(L_f[k] - L0 * fibs[fib_n - k] / fibs[fib_n]) for k in range(len(L_f) - 1)
    )
    last_ratio_fib = r_f[-1]
    prev_ratios_fib = r_f[-5:]

    # График задания 3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    ax1.semilogy(range(len(L_d1)), L_d1, "o-", markersize=4, linewidth=1.7, color="tab:red",
                 label=f"Дихотомия ($\\delta=\\varepsilon_x$, $N_f$={res_dich_1['nf']})")
    ax1.semilogy(range(len(L_d2)), L_d2, "v--", markersize=3.5, linewidth=1.4, color="tab:orange",
                 label=f"Дихотомия ($\\delta=0.2\\varepsilon_x$, $N_f$={res_dich_2['nf']})")
    ax1.semilogy(range(len(L_g)), L_g, "s-", markersize=3.5, linewidth=1.7, color="tab:blue",
                 label=f"Золотое сечение ($N_f$={res_gold['nf']})")
    ax1.semilogy(range(len(L_f)), L_f, "^-", markersize=3.5, linewidth=1.7, color="tab:green",
                 label=f"Фибоначчи ($n$={fib_n}, $N_f$={res_fib['nf']})")
    ax1.axhline(2 * eps_x, color="gray", linestyle=":", linewidth=1.3, label="$2\\varepsilon_x = 2\\cdot 10^{-4}$")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_xlabel("Номер итерации $k$")
    ax1.set_ylabel("Длина интервала $L_k$ (лог. шкала)")
    ax1.set_title("Убывание длины интервала $L_k$")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(range(len(r_d1)), r_d1, "o-", markersize=4, linewidth=1.7, color="tab:red",
             label="Дихотомия ($\\delta=\\varepsilon_x$)")
    ax2.plot(range(len(r_d2)), r_d2, "v--", markersize=3.5, linewidth=1.4, color="tab:orange",
             label="Дихотомия ($\\delta=0.2\\varepsilon_x$)")
    ax2.plot(range(len(r_g)), r_g, "s-", markersize=3.5, linewidth=1.7, color="tab:blue",
             label="Золотое сечение")
    ax2.plot(range(len(r_f)), r_f, "^-", markersize=3.5, linewidth=1.7, color="tab:green",
             label="Фибоначчи")
    ax2.axhline(PHI, color="tab:blue", linestyle=":", linewidth=1.1, alpha=0.7, label="$\\varphi \\approx 0.6180$")
    ax2.axhline(0.5, color="gray", linestyle=":", linewidth=1.1, alpha=0.8, label="$0.5$")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_xlabel("Номер итерации $k$")
    ax2.set_ylabel("Отношение $r_k = L_{k+1}/L_k$")
    ax2.set_title("Коэффициент сокращения $r_k$")
    ax2.set_ylim(0.46, 0.84)
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2)

    fig.suptitle("Задание 3: изменение интервала неопределенности на $f(x)=(x-0.37)^2$, $[-2, 2]$, $\\varepsilon_x=10^{-4}$", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task3_interval_and_ratio.png"), bbox_inches="tight")
    plt.close(fig)

    print(
        f"[Task 3] dich(eps): it={res_dich_1['iterations']}, nf={res_dich_1['nf']}, r_last={r_d1[-1]:.4f}; "
        f"gold: it={res_gold['iterations']}, nf={res_gold['nf']}; "
        f"fib(n={fib_n}): it={res_fib['iterations']}, nf={res_fib['nf']}, r_tail={[round(x, 4) for x in prev_ratios_fib]}"
    )

    return {
        "eps_x": eps_x,
        "dichotomy_delta_eps": {
            "iterations": res_dich_1["iterations"],
            "nf": res_dich_1["nf"],
            "L_final": res_dich_1["length"],
            "r_first": r_d1[0],
            "r_last": r_d1[-1],
            "max_abs_err_vs_formula": max_err_d1,
        },
        "dichotomy_delta_02eps": {
            "iterations": res_dich_2["iterations"],
            "nf": res_dich_2["nf"],
            "L_final": res_dich_2["length"],
            "r_first": r_d2[0],
            "r_last": r_d2[-1],
        },
        "golden": {
            "iterations": res_gold["iterations"],
            "nf": res_gold["nf"],
            "L_final": res_gold["length"],
            "r_min": min(r_g),
            "r_max": max(r_g),
            "max_abs_err_vs_formula": max_err_g,
        },
        "fibonacci": {
            "fib_n": fib_n,
            "F_n": fibs[fib_n],
            "iterations": res_fib["iterations"],
            "nf": res_fib["nf"],
            "L_final": res_fib["length"],
            "r_first": r_f[0],
            "r_tail_5": prev_ratios_fib,
            "r_last": last_ratio_fib,
            "max_abs_err_vs_formula_before_last": max_err_f_body,
        },
    }


def run_task4():
    """Задание 4: сравнение функций, точности и бюджета."""
    a, b = -2.0, 2.0
    out = {}

    # 4.1 Отдельная проверка f0(x)=1 и (x-2)^2 при eps_x = 1e-4
    special_rows = []
    for fname, meta in SPECIAL_META.items():
        for mname, runner in [
            ("grid", lambda fn: grid_search(fn, a, b, eps_x=1e-4)),
            ("dichotomy", lambda fn: dichotomy(fn, a, b, eps_x=1e-4, delta=0.5e-4)),
            ("golden", lambda fn: golden_section(fn, a, b, eps_x=1e-4)),
            ("fibonacci", lambda fn: fibonacci_search(fn, a, b, eps_x=1e-4)),
        ]:
            res = runner(meta["fn"])
            ex, ef = eval_errors(res, meta)
            special_rows.append(
                {
                    "func": fname,
                    "method": mname,
                    "eps_x": 1e-4,
                    "nf": res["nf"],
                    "iterations": res["iterations"],
                    "length": res["length"],
                    "x_hat": res["x_hat"],
                    "E_x": ex,
                    "E_f": ef,
                    "stop_reason": res["stop_reason"],
                }
            )
    out["special_checks"] = special_rows

    # 4.2 Заданная точность: f1..f6 x 4 метода x eps in {1e-2, 1e-4, 1e-6}
    eps_list = [1e-2, 1e-4, 1e-6]
    tol_rows = []
    for fname, meta in FUNCTIONS_META.items():
        fn = meta["fn"]
        for eps in eps_list:
            for mname, runner in [
                ("grid", lambda f_call, e=eps: grid_search(f_call, a, b, eps_x=e)),
                ("dichotomy", lambda f_call, e=eps: dichotomy(f_call, a, b, eps_x=e, delta=0.5 * e)),
                ("golden", lambda f_call, e=eps: golden_section(f_call, a, b, eps_x=e)),
                ("fibonacci", lambda f_call, e=eps: fibonacci_search(f_call, a, b, eps_x=e)),
            ]:
                res = runner(fn)
                ex, ef = eval_errors(res, meta)
                tol_rows.append(
                    {
                        "func": fname,
                        "method": mname,
                        "eps_x": eps,
                        "nf": res["nf"],
                        "theoretical_nodes": res.get("theoretical_nodes"),
                        "iterations": res["iterations"],
                        "length": res["length"],
                        "x_hat": res["x_hat"],
                        "E_x": ex,
                        "E_f": ef,
                        "stop_reason": res["stop_reason"],
                    }
                )
    out["fixed_tolerance"] = tol_rows

    # 4.3 Заданный бюджет: f3 и f6 при N in {10, 20, 40}
    budgets = [10, 20, 40]
    budget_rows = []
    for fname in ["f3", "f6"]:
        meta = FUNCTIONS_META[fname]
        fn = meta["fn"]
        for N in budgets:
            for mname, runner in [
                ("grid", lambda f_call, B=N: grid_search(f_call, a, b, budget=B)),
                ("dichotomy", lambda f_call, B=N: dichotomy(f_call, a, b, budget=B, delta=1e-9)),
                ("golden", lambda f_call, B=N: golden_section(f_call, a, b, budget=B)),
                ("fibonacci", lambda f_call, B=N: fibonacci_search(f_call, a, b, budget=B)),
            ]:
                res = runner(fn)
                assert res["nf"] <= N, f"Budget exceeded: {mname} {fname} N={N} nf={res['nf']}"
                ex, ef = eval_errors(res, meta)
                budget_rows.append(
                    {
                        "func": fname,
                        "method": mname,
                        "budget": N,
                        "nf": res["nf"],
                        "iterations": res["iterations"],
                        "length": res["length"],
                        "x_hat": res["x_hat"],
                        "E_x": ex,
                        "E_f": ef,
                        "stop_reason": res["stop_reason"],
                    }
                )
    out["fixed_budget"] = budget_rows

    # сохраняем таблицы в csv
    pd.DataFrame(tol_rows).to_csv(os.path.join(RES_DIR, "task4_tolerance.csv"), index=False)
    pd.DataFrame(budget_rows).to_csv(os.path.join(RES_DIR, "task4_budget.csv"), index=False)

    # График 4.4а: Зависимость N_f от требуемой точности eps_x (для f3)
    eps_curve = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    nf_curves = {"grid": [], "dichotomy": [], "golden": [], "fibonacci": []}
    for e in eps_curve:
        r_gr = grid_search(f3, a, b, eps_x=e)
        nf_curves["grid"].append(r_gr["nf"] if r_gr["nf"] is not None else r_gr["theoretical_nodes"])
        nf_curves["dichotomy"].append(dichotomy(f3, a, b, eps_x=e, delta=0.5 * e)["nf"])
        nf_curves["golden"].append(golden_section(f3, a, b, eps_x=e)["nf"])
        nf_curves["fibonacci"].append(fibonacci_search(f3, a, b, eps_x=e)["nf"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    # левая панель: все 4 метода в лог-лог масштабе
    ax1.loglog(eps_curve[:4], nf_curves["grid"][:4], "D-", color="tab:purple", linewidth=1.8, markersize=5, label="Сетка (замер)")
    ax1.loglog(eps_curve[3:], nf_curves["grid"][3:], "D--", color="tab:purple", alpha=0.55, linewidth=1.4, markersize=5, label="Сетка (теор., > $10^5$)")
    ax1.loglog(eps_curve, nf_curves["dichotomy"], "o-", color="tab:red", linewidth=1.8, markersize=5, label="Дихотомия ($\\delta=0.5\\varepsilon_x$)")
    ax1.loglog(eps_curve, nf_curves["golden"], "s-", color="tab:blue", linewidth=1.8, markersize=5, label="Золотое сечение")
    ax1.loglog(eps_curve, nf_curves["fibonacci"], "^-", color="tab:green", linewidth=1.8, markersize=5, label="Фибоначчи")
    ax1.axhline(1e5, color="gray", linestyle=":", linewidth=1.2, label="Лимит $10^5$")
    ax1.invert_xaxis()
    ax1.set_ylim(5, 2e7)
    ax1.set_xlabel("Требуемая точность $\\varepsilon_x$ (лог. шкала)")
    ax1.set_ylabel("Число обращений $N_f$ (лог. шкала)")
    ax1.set_title("Все методы (лог-лог)")
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # правая панель: последовательные методы в полулогарифмическом масштабе
    ax2.semilogx(eps_curve, nf_curves["dichotomy"], "o-", color="tab:red", linewidth=1.8, markersize=5.5, label="Дихотомия")
    ax2.semilogx(eps_curve, nf_curves["golden"], "s-", color="tab:blue", linewidth=1.8, markersize=5.5, label="Золотое сечение")
    ax2.semilogx(eps_curve, nf_curves["fibonacci"], "^-", color="tab:green", linewidth=1.8, markersize=5.5, label="Фибоначчи")
    ax2.invert_xaxis()
    ax2.set_xlabel("Требуемая точность $\\varepsilon_x$ (лог. шкала)")
    ax2.set_ylabel("Число обращений $N_f$ (линейная шкала)")
    ax2.set_title("Последовательные методы (линейный рост по $\\log(1/\\varepsilon_x)$)")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Задание 4: зависимость затрат $N_f$ от требуемой точности $\\varepsilon_x$ на $f_3(x)=(x-0.37)^2$", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task4_nf_vs_eps.png"), bbox_inches="tight")
    plt.close(fig)

    # График 4.4б: Итоговая длина L и ошибка E_x от бюджета N на f3 и f6
    N_grid = [8, 10, 12, 16, 20, 26, 32, 40]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    method_styles = [
        ("grid", "Сетка", "D-", "tab:purple"),
        ("dichotomy", "Дихотомия", "o-", "tab:red"),
        ("golden", "Золотое сечение", "s-", "tab:blue"),
        ("fibonacci", "Фибоначчи", "^-", "tab:green"),
    ]
    for mkey, mlabel, fmt, col in method_styles:
        Ls_f3, Ex_f3, Ex_f6 = [], [], []
        nfs_f3 = []
        for N in N_grid:
            if mkey == "grid":
                r3 = grid_search(f3, a, b, budget=N)
                r6 = grid_search(f6, a, b, budget=N)
            elif mkey == "dichotomy":
                r3 = dichotomy(f3, a, b, budget=N, delta=1e-9)
                r6 = dichotomy(f6, a, b, budget=N, delta=1e-9)
            elif mkey == "golden":
                r3 = golden_section(f3, a, b, budget=N)
                r6 = golden_section(f6, a, b, budget=N)
            else:
                r3 = fibonacci_search(f3, a, b, budget=N)
                r6 = fibonacci_search(f6, a, b, budget=N)
            nfs_f3.append(N)
            Ls_f3.append(r3["length"])
            Ex_f3.append(max(FUNCTIONS_META["f3"]["dist_x"](r3["x_hat"]), 1e-16))
            Ex_f6.append(FUNCTIONS_META["f6"]["dist_x"](r6["x_hat"]))

        axes[0].semilogy(nfs_f3, Ls_f3, fmt, color=col, linewidth=1.7, markersize=4.5, label=mlabel)
        axes[1].semilogy(nfs_f3, Ex_f3, fmt, color=col, linewidth=1.7, markersize=4.5, label=mlabel)
        axes[2].plot(nfs_f3, Ex_f6, fmt, color=col, linewidth=1.7, markersize=4.5, label=mlabel)

    axes[0].set_title("Итоговая длина $L$ на $f_3$")
    axes[0].set_xlabel("Бюджет $N$")
    axes[0].set_ylabel("Длина интервала $L$ (лог.)")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Ошибка $E_x$ на $f_3(x)=(x-0.37)^2$")
    axes[1].set_xlabel("Бюджет $N$")
    axes[1].set_ylabel("$E_x$ (лог. шкала)")

    axes[2].set_title("Ошибка $E_x$ на $f_6$ (плато минимумов)")
    axes[2].set_xlabel("Бюджет $N$")
    axes[2].set_ylabel("$E_x$ (линейная шкала)")

    fig.suptitle("Задание 4: зависимость длины интервала и ошибки $E_x$ от бюджета $N$", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task4_budget_curves.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"[Task 4] Завершено: {len(tol_rows)} запусков по точности, {len(budget_rows)} по бюджету.")
    return out


def run_task5():
    """Задание 5: неунимодальная функция g(x) = min{(x-1.2)^2, (x+0.8)^2 + 0.15}."""
    eps_x = 1e-4
    x_star = 1.2
    f_star = 0.0
    x_break = 0.1625  # (x-1.2)^2 = (x+0.8)^2 + 0.15 => 4x = 0.65

    intervals = [("[-2, 2]", -2.0, 2.0), ("[0.5, 2]", 0.5, 2.0)]
    results = {}

    for label, a, b in intervals:
        rows = []
        histories = {}
        for mname, runner in [
            ("grid", lambda: grid_search(g_nonunimodal, a, b, eps_x=eps_x)),
            ("dichotomy", lambda: dichotomy(g_nonunimodal, a, b, eps_x=eps_x, delta=0.5 * eps_x)),
            ("golden", lambda: golden_section(g_nonunimodal, a, b, eps_x=eps_x)),
            ("fibonacci", lambda: fibonacci_search(g_nonunimodal, a, b, eps_x=eps_x)),
        ]:
            res = runner()
            ex = abs(res["x_hat"] - x_star)
            ef = res["f_hat"] - f_star

            # Ищем первый шаг, на котором x_star = 1.2 исключен из интервала
            excl_step = None
            for h in res["history"]:
                if h["a"] <= x_star <= h["b"] and not (h["a_new"] <= x_star <= h["b_new"]):
                    excl_step = {
                        "k": h["k"],
                        "a": h["a"],
                        "b": h["b"],
                        "c": h["c"],
                        "d": h["d"],
                        "fc": h.get("fc"),
                        "fd": h.get("fd"),
                        "branch": h.get("branch"),
                        "a_new": h["a_new"],
                        "b_new": h["b_new"],
                    }
                    break

            rows.append(
                {
                    "interval": label,
                    "method": mname,
                    "nf": res["nf"],
                    "iterations": res["iterations"],
                    "final_interval": res["interval"],
                    "length": res["length"],
                    "x_hat": res["x_hat"],
                    "g_hat": res["f_hat"],
                    "E_x": ex,
                    "E_f": ef,
                    "stop_reason": res["stop_reason"],
                    "global_min_excluded": excl_step is not None,
                    "first_exclusion": excl_step,
                }
            )
            histories[mname] = res["history"]
        results[label] = {"rows": rows, "histories": histories}
        for r in rows:
            print(
                f"[Task 5] {label} {r['method']:9s}: x_hat={r['x_hat']:.6f}, E_x={r['E_x']:.6f}, "
                f"E_f={r['E_f']:.6f}, excl={r['first_exclusion']['k'] if r['first_exclusion'] else None}"
            )

    # График 1: g(x) на [-2, 2] и [0.5, 2]
    xs_full = np.linspace(-2.0, 2.0, 1000)
    ys_full = [g_nonunimodal(x) for x in xs_full]
    xs_sub = np.linspace(0.5, 2.0, 400)
    ys_sub = [g_nonunimodal(x) for x in xs_sub]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    lbl_box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2}
    ax1.plot(xs_full, ys_full, color="#222222", linewidth=2.0, label="$g(x)$")
    ax1.plot(xs_full, (xs_full - 1.2) ** 2, "--", color="tab:blue", alpha=0.45, linewidth=1.1, label="$(x-1.2)^2$")
    ax1.plot(xs_full, (xs_full + 0.8) ** 2 + 0.15, ":", color="tab:orange", alpha=0.55, linewidth=1.2, label="$(x+0.8)^2+0.15$")
    ax1.scatter([-0.8, 1.2, x_break], [0.15, 0.0, g_nonunimodal(x_break)],
                color=["tab:orange", "tab:green", "tab:red"], zorder=5, s=45)
    ax1.annotate("Лок. мин.\n$(-0.8, 0.15)$", (-0.8, 0.15), xytext=(-1.92, 1.15),
                 arrowprops={"arrowstyle": "->", "color": "tab:orange"}, fontsize=8.3, bbox=lbl_box)
    ax1.annotate("Излом (лок. макс.)\n$x=0.1625$", (x_break, g_nonunimodal(x_break)), xytext=(-0.48, 2.30),
                 arrowprops={"arrowstyle": "->", "color": "tab:red"}, fontsize=8.3, bbox=lbl_box)
    ax1.annotate("Глоб. мин.\n$(1.2, 0)$", (1.2, 0.0), xytext=(0.68, 1.08),
                 arrowprops={"arrowstyle": "->", "color": "tab:green"}, fontsize=8.3, bbox=lbl_box)
    ax1.set_ylim(-0.15, 3.0)
    ax1.set_title("На $[-2, 2]$: унимодальность нарушена")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$g(x)$")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(xs_sub, ys_sub, color="tab:green", linewidth=2.0, label="$g(x)=(x-1.2)^2$")
    ax2.scatter([1.2], [0.0], color="tab:green", zorder=5, s=45)
    ax2.annotate("Единственный мин.\n$(1.2, 0)$", (1.2, 0.0), xytext=(0.90, 0.27),
                 arrowprops={"arrowstyle": "->", "color": "tab:green"}, fontsize=8.3, bbox=lbl_box)
    ax2.set_title("На $[0.5, 2]$: функция унимодальна")
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$g(x)$")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Задание 5: функция $g(x) = \\min\\{(x-1.2)^2, (x+0.8)^2 + 0.15\\}$", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task5_nonunimodal_func.png"), bbox_inches="tight")
    plt.close(fig)

    # История интервалов на [-2, 2] для 3 последовательных методов
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharey=True)
    for ax, (mkey, mtitle) in zip(
        axes, [("dichotomy", "Дихотомия"), ("golden", "Золотое сечение"), ("fibonacci", "Фибоначчи")]
    ):
        hist = results["[-2, 2]"]["histories"][mkey]
        show_n = min(10, len(hist))
        ax.hlines(0, -2.0, 2.0, color="#333333", linewidth=2.5)
        for idx in range(show_n):
            h = hist[idx]
            contains_glob = h["a_new"] <= x_star <= h["b_new"]
            col = "tab:green" if contains_glob else "tab:red"
            ax.hlines(idx + 1, h["a_new"], h["b_new"], color=col, linewidth=2.8)
            ax.scatter([h["c"], h["d"]], [idx, idx], color="tab:blue", s=18, zorder=5)
        ax.axvline(x_star, color="tab:green", linestyle="--", linewidth=1.2, label="$x_* = 1.2$")
        ax.axvline(-0.8, color="tab:orange", linestyle=":", linewidth=1.2, label="$x_{\\mathrm{loc}} = -0.8$")
        ax.set_title(mtitle)
        ax.set_xlabel("$x$")
        ax.set_xlim(-2.1, 2.1)
        ax.invert_yaxis()
        ax.legend(loc="lower left", fontsize=7.8)
    axes[0].set_ylabel("Номер шага $k$")
    fig.suptitle("История интервалов на $[-2, 2]$ (зеленый - содержит $x_*=1.2$, красный - потерян)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task5_intervals_history.png"), bbox_inches="tight")
    plt.close(fig)

    # Сохраняем JSON (сжатые истории, первые 12 шагов для отчета)
    serializable = {}
    for label in results:
        serializable[label] = {
            "rows": results[label]["rows"],
            "histories_head": {
                m: results[label]["histories"][m][:12] for m in ["dichotomy", "golden", "fibonacci"]
            },
        }
    return serializable


def run_task6():
    """Задание 6: масштабирование f_tilde(x) = A*f(x) + B для f3 и f5 (золотое сечение, eps=1e-6)."""
    a, b = -2.0, 2.0
    eps_x = 1e-6
    A_vals = [1e-12, 1.0, 1e12]
    B_vals = [0.0, 1e16]

    mp.mp.dps = 80
    c_mp = mp.mpf("0.37")

    out = {"rows": [], "mpmath_checks": []}

    for fname in ["f3", "f5"]:
        meta = FUNCTIONS_META[fname]
        base_fn = meta["fn"]
        base_res = golden_section(base_fn, a, b, eps_x=eps_x)
        base_hist = base_res["history"]

        for B in B_vals:
            for A in A_vals:
                def scaled_fn(x, _f=base_fn, _A=A, _B=B):
                    return _A * _f(x) + _B

                res = golden_section(scaled_fn, a, b, eps_x=eps_x)
                ex = meta["dist_x"](res["x_hat"])
                ef_orig = base_fn(res["x_hat"]) - meta["f_star"]
                # наивная разность смещенных значений
                f_tilde_star = A * meta["f_star"] + B
                ef_scaled_naive = (res["f_hat"] - f_tilde_star) / A

                # первый шаг, где ветвление разошлось с базовым (A=1, B=0)
                first_div = None
                for k in range(min(len(base_hist), len(res["history"]))):
                    if res["history"][k]["branch"] != base_hist[k]["branch"]:
                        hk = res["history"][k]
                        hb = base_hist[k]
                        # проверка в mpmath (80 знаков)
                        c_m = mp.mpf(repr(hk["c"]))
                        d_m = mp.mpf(repr(hk["d"]))
                        p_exp = 2 if fname == "f3" else 4
                        fc_exact = (c_m - c_mp) ** p_exp
                        fd_exact = (d_m - c_mp) ** p_exp
                        A_m = mp.mpf(repr(A))
                        B_m = mp.mpf(repr(B))
                        fc_tilde_exact = A_m * fc_exact + B_m
                        fd_tilde_exact = A_m * fd_exact + B_m
                        true_branch = "left" if fc_exact <= fd_exact else "right"
                        first_div = {
                            "k": k,
                            "c": hk["c"],
                            "d": hk["d"],
                            "float_fc_tilde": hk["fc"],
                            "float_fd_tilde": hk["fd"],
                            "float_equal": hk["fc"] == hk["fd"],
                            "scaled_branch": hk["branch"],
                            "base_branch": hb["branch"],
                            "mpmath_true_branch": true_branch,
                            "mpmath_fc_orig": mp.nstr(fc_exact, 15),
                            "mpmath_fd_orig": mp.nstr(fd_exact, 15),
                            "mpmath_diff_tilde": mp.nstr(fc_tilde_exact - fd_tilde_exact, 15),
                        }
                        out["mpmath_checks"].append({"func": fname, "A": A, "B": B, **first_div})
                        break

                row = {
                    "func": fname,
                    "A": A,
                    "B": B,
                    "nf": res["nf"],
                    "iterations": res["iterations"],
                    "interval": res["interval"],
                    "length": res["length"],
                    "x_hat": res["x_hat"],
                    "E_x": ex,
                    "E_f_orig": ef_orig,
                    "E_f_from_scaled": ef_scaled_naive,
                    "stop_reason": res["stop_reason"],
                    "matches_base_branches": first_div is None and len(res["history"]) == len(base_hist),
                    "first_divergence_k": first_div["k"] if first_div else None,
                }
                out["rows"].append(row)
                print(
                    f"[Task 6] {fname} A={A:7.0e} B={B:6.0e}: x_hat={res['x_hat']:+.8f}, "
                    f"E_x={ex:.3e}, E_f_orig={ef_orig:.3e}, E_f_scaled={ef_scaled_naive:.3e}, "
                    f"div_k={row['first_divergence_k']}"
                )

    # График задания 6: ошибка E_x в зависимости от (A, B) для f3 и f5
    labels_ab = ["$A=10^{-12}$\n$B=0$", "$A=1$\n$B=0$", "$A=10^{12}$\n$B=0$",
                 "$A=10^{-12}$\n$B=10^{16}$", "$A=1$\n$B=10^{16}$", "$A=10^{12}$\n$B=10^{16}$"]
    ex_f3 = [max(r["E_x"], 1e-16) for r in out["rows"] if r["func"] == "f3"]
    ex_f5 = [max(r["E_x"], 1e-16) for r in out["rows"] if r["func"] == "f5"]

    x_pos = np.arange(len(labels_ab))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.bar(x_pos - width / 2, ex_f3, width, color="tab:blue", edgecolor="#1b4f72", label="$f_3(x)=(x-0.37)^2$")
    ax.bar(x_pos + width / 2, ex_f5, width, color="tab:orange", edgecolor="#935116", label="$f_5(x)=(x-0.37)^4$")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 25.0)
    ax.axhline(eps_x, color="tab:green", linestyle="--", linewidth=1.3, label="Требуемая точность $\\varepsilon_x = 10^{-6}$")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_ab, fontsize=8.5)
    ax.set_ylabel("Фактическая ошибка $E_x$ (лог. шкала)")
    ax.set_title("Задание 6: влияние масштабирования $\\tilde{f}(x) = Af(x)+B$ на ошибку $E_x$ (золотое сечение)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task6_scaling_effect.png"))
    plt.close(fig)

    return out


def run_task7():
    """Задание 7: метод Брента vs золотое сечение на f3, f4, f5 при eps in {1e-4, 1e-6}."""
    a, b = -2.0, 2.0
    funcs = ["f3", "f4", "f5"]
    eps_list = [1e-4, 1e-6]
    rows = []
    histories_1e6 = {}

    for fname in funcs:
        meta = FUNCTIONS_META[fname]
        fn = meta["fn"]
        for eps in eps_list:
            r_gold = golden_section(fn, a, b, eps_x=eps)
            r_brent_std = brent_search(fn, a, b, eps_x=eps, stop_mode="brent")
            r_brent_int = brent_search(fn, a, b, eps_x=eps, stop_mode="interval")

            for label, res in [
                ("golden", r_gold),
                ("brent_std", r_brent_std),
                ("brent_interval", r_brent_int),
            ]:
                ex, ef = eval_errors(res, meta)
                rows.append(
                    {
                        "func": fname,
                        "eps_x": eps,
                        "method": label,
                        "nf": res["nf"],
                        "iterations": res["iterations"],
                        "parabolic_steps": res.get("parabolic_steps"),
                        "golden_steps": res.get("golden_steps"),
                        "length": res["length"],
                        "x_hat": res["x_hat"],
                        "E_x": ex,
                        "E_f": ef,
                        "stop_reason": res["stop_reason"],
                    }
                )
                print(
                    f"[Task 7] {fname} eps={eps:.0e} {label:14s}: nf={res['nf']:2d}, it={res['iterations']:2d}, "
                    f"parab={res.get('parabolic_steps')}, gold={res.get('golden_steps')}, "
                    f"L={res['length']:.3e}, E_x={ex:.3e}, E_f={ef:.3e}"
                )

            if eps == 1e-6:
                histories_1e6[fname] = {
                    "golden": r_gold["history"],
                    "brent_std": r_brent_std["history"],
                    "brent_interval": r_brent_int["history"],
                }

    # График задания 7: динамика L_k (золотое сечение vs Брент) с отметкой типа шага при eps=1e-6
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    titles = {
        "f3": "$f_3(x)=(x-0.37)^2$ (гладкая)",
        "f4": "$f_4(x)=|x-0.37|$ (излом)",
        "f5": "$f_5(x)=(x-0.37)^4$ (вырожденная)",
    }
    for ax, fname in zip(axes, funcs):
        hg = histories_1e6[fname]["golden"]
        hb = histories_1e6[fname]["brent_std"]

        Lg = [4.0] + [h["L_new"] for h in hg]
        Lb = [4.0] + [h["L_new"] for h in hb]

        ax.semilogy(range(len(Lg)), Lg, "-", color="tab:blue", linewidth=1.8, label="Золотое сечение")
        ax.semilogy(range(len(Lb)), Lb, "-", color="#222222", linewidth=1.6, label="Брент (траектория)")

        p_ks = [h["k"] + 1 for h in hb if h["step_type"] == "parabolic"]
        p_Ls = [h["L_new"] for h in hb if h["step_type"] == "parabolic"]
        g_ks = [h["k"] + 1 for h in hb if h["step_type"] == "golden"]
        g_Ls = [h["L_new"] for h in hb if h["step_type"] == "golden"]

        ax.scatter(p_ks, p_Ls, color="tab:green", marker="o", s=34, zorder=5, label="Шаг параболы")
        ax.scatter(g_ks, g_Ls, color="tab:orange", marker="^", s=34, zorder=5, label="Шаг зол. сеч.")
        ax.axhline(2e-6, color="gray", linestyle=":", linewidth=1.1)
        ax.set_title(titles[fname])
        ax.set_xlabel("Итерация $k$")
        if fname == "f3":
            ax.set_ylabel("Длина интервала $L_k$ (лог.)")
            ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Задание 7: метод Брента (стд.) и золотое сечение ($\\varepsilon_x = 10^{-6}$)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task7_brent_vs_golden.png"), bbox_inches="tight")
    plt.close(fig)

    return {"rows": rows}


def main():
    all_results = {
        "task3": run_task3(),
        "task4": run_task4(),
        "task5": run_task5(),
        "task6": run_task6(),
        "task7": run_task7(),
    }
    out_path = os.path.join(RES_DIR, "lab2_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nРезультаты ЛР2 сохранены в {out_path}")


if __name__ == "__main__":
    main()
