# Эксперименты и графики для ЛР 1.

import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import (
    SPARSE_K,
    build_sparse_y,
    count_fastpow,
    count_iter,
    count_naive,
    count_sp_fastpow,
    count_sp_iter,
    count_sp_naive,
    get_perturbations,
    kappa_lab,
    relative_param_change,
    sensitivity_from_values,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# настройки графиков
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


def measure_time(fn, *args, min_total_sec=0.04, trials=7):
    # пробный запуск, чтобы понять порядок времени
    t0 = time.perf_counter()
    fn(*args)
    dt = time.perf_counter() - t0

    if dt >= 2.0:
        return dt

    if dt >= 0.25:
        runs = [dt]
        for _ in range(2):
            s = time.perf_counter()
            fn(*args)
            runs.append(time.perf_counter() - s)
        return min(runs)

    reps = max(1, int(min_total_sec / max(dt, 1e-9)))
    reps = min(reps, 5000)
    runs = []
    for _ in range(trials):
        s = time.perf_counter()
        for _ in range(reps):
            fn(*args)
        runs.append((time.perf_counter() - s) / reps)
    return min(runs)


def linear_regression_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den
    intercept = my - slope * mx
    return slope, intercept


def run_section_6_1():
    """6.1 Проверочная таблица."""
    cases = [
        (2, 7, 4, 2),
        (2, 7, 3, 0),
        (3, 11, 1, 1),  # в методичке опечатка: на самом деле 3
        (0, 7, 0, 1),   # в методичке опечатка: на самом деле 6
        (0, 7, 1, 1),
    ]
    rows = []
    for a, b, c, pdf_val in cases:
        v_naive = count_naive(a, b, c)
        v_fast = count_fastpow(a, b, c)
        v_iter = count_iter(a, b, c)
        assert v_naive == v_fast == v_iter, f"Mismatch on {(a, b, c)}"
        solutions = [y for y in range(b) if pow(a, y, b) == c]
        rows.append(
            {
                "a": a,
                "b": b,
                "c": c,
                "pdf_val": pdf_val,
                "count_naive": v_naive,
                "count_fastpow": v_fast,
                "count_iter": v_iter,
                "solutions_y": solutions,
            }
        )
    return rows


def run_section_6_2():
    """6.2 Замеры времени на полном диапазоне + log-log график."""
    bs = [100, 300, 1000, 3000, 10000]
    a, c = 2, 1
    results = {"bs": bs, "a": a, "c": c, "times": {"naive": [], "fastpow": [], "iter": []}}

    for b in bs:
        # Проверка совпадения ответов
        v1 = count_naive(a, b, c) if b <= 3000 else None
        v2 = count_fastpow(a, b, c)
        v3 = count_iter(a, b, c)
        assert v2 == v3
        if v1 is not None:
            assert v1 == v2

        t_naive = measure_time(count_naive, a, b, c)
        t_fast = measure_time(count_fastpow, a, b, c)
        t_iter = measure_time(count_iter, a, b, c)

        results["times"]["naive"].append(t_naive)
        results["times"]["fastpow"].append(t_fast)
        results["times"]["iter"].append(t_iter)
        print(
            f"[6.2] b={b:5d}: naive={t_naive:.6f}s, fastpow={t_fast:.6f}s, iter={t_iter:.6f}s"
        )

    log_bs = [math.log10(b) for b in bs]
    slopes = {}
    for key in ["naive", "fastpow", "iter"]:
        log_ts = [math.log10(t) for t in results["times"][key]]
        slope_all, intercept_all = linear_regression_slope(log_bs, log_ts)
        # Наклон по старшим точкам (b >= 1000), где меньше накладных расходов
        slope_hi, _ = linear_regression_slope(log_bs[2:], log_ts[2:])
        slopes[key] = {"all": slope_all, "intercept_all": intercept_all, "tail_ge_1000": slope_hi}

    ratio_10k = results["times"]["naive"][-1] / results["times"]["iter"][-1]
    ratio_fast_naive_10k = results["times"]["naive"][-1] / results["times"]["fastpow"][-1]
    # Экстраполяция для b = 10^5: квадратичный закон от b=10^4 и степенная регрессия
    extrap_quad = results["times"]["naive"][-1] * (100000 / 10000) ** 2
    s_n = slopes["naive"]["all"]
    ic_n = slopes["naive"]["intercept_all"]
    extrap_reg = 10 ** (s_n * math.log10(100000) + ic_n)

    results["slopes"] = slopes
    results["ratio_naive_to_iter_10k"] = ratio_10k
    results["ratio_naive_to_fastpow_10k"] = ratio_fast_naive_10k
    results["extrap_naive_100k_quad_sec"] = extrap_quad
    results["extrap_naive_100k_reg_sec"] = extrap_reg

    # График log-log
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.loglog(
        bs,
        results["times"]["naive"],
        "o-",
        linewidth=2,
        markersize=6,
        color="tab:red",
        label=f"count_naive (наклон $\\approx$ {slopes['naive']['all']:.2f})",
    )
    ax.loglog(
        bs,
        results["times"]["fastpow"],
        "s-",
        linewidth=2,
        markersize=6,
        color="tab:blue",
        label=f"count_fastpow (наклон $\\approx$ {slopes['fastpow']['all']:.2f})",
    )
    ax.loglog(
        bs,
        results["times"]["iter"],
        "^-",
        linewidth=2,
        markersize=6,
        color="tab:green",
        label=f"count_iter (наклон $\\approx$ {slopes['iter']['all']:.2f})",
    )

    # Эталонные пунктирные линии наклона 2 и 1
    ref_b = [100, 10000]
    t0_naive = results["times"]["naive"][0]
    ax.loglog(
        ref_b,
        [t0_naive * 1.4, t0_naive * 1.4 * (10000 / 100) ** 2],
        ":",
        color="gray",
        linewidth=1.2,
        label="ориентир $O(b^2)$ (наклон 2)",
    )
    t0_iter = results["times"]["iter"][0]
    ax.loglog(
        ref_b,
        [t0_iter * 0.65, t0_iter * 0.65 * (10000 / 100)],
        "--",
        color="gray",
        linewidth=1.2,
        label="ориентир $O(b)$ (наклон 1)",
    )

    ax.set_xlabel("Модуль $b$ (логарифмическая шкала)")
    ax.set_ylabel("Время выполнения, с (логарифмическая шкала)")
    ax.set_title("Время работы реализаций на полном диапазоне ($a = 2, c = 1$)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "timing_full.png"))
    plt.close(fig)

    return results


def run_section_7_2():
    """Раздел 7.2: таблицы возмущений, 10 точек, проблема x=0, мини-исследование b <= 50."""
    out = {}

    # 7.2.1 Таблица возмущений c -> (c+1) mod b для b in {7,11,13,17}, a in {2,3,5}
    bs_small = [7, 11, 13, 17]
    as_small = [2, 3, 5]
    c_table = []
    c_jumps = []
    for b in bs_small:
        for a in as_small:
            for c in range(b):
                n1 = count_iter(a, b, c)
                c2 = (c + 1) % b
                n2 = count_iter(a, b, c2)
                row = {"a": a, "b": b, "c": c, "n": n1, "c_next": c2, "n_next": n2, "diff": n2 - n1}
                c_table.append(row)
                if abs(n2 - n1) >= 2:
                    c_jumps.append(row)

    out["task_7_2_1_c_table"] = c_table
    out["task_7_2_1_jumps_ge2"] = sorted(c_jumps, key=lambda r: (-abs(r["diff"]), r["b"], r["a"], r["c"]))

    # 7.2.2 Полные таблицы возмущений a -> a+-1 и b -> b+-1 для всех b, a, c и сводная статистика
    a_pert_rows = []
    b_pert_rows = []
    pert_stats = {"c": [], "a": [], "b": []}
    for b in bs_small:
        for a in as_small:
            for c in range(b):
                n0 = count_iter(a, b, c)
                n_ap = count_iter((a + 1) % b, b, c)
                n_am = count_iter((a - 1) % b, b, c)
                n_bp = count_iter(a % (b + 1), b + 1, c % (b + 1))
                n_bm = count_iter(a % (b - 1), b - 1, c % (b - 1))
                a_pert_rows.append(
                    {"a": a, "b": b, "c": c, "n": n0, "n_a_minus": n_am, "n_a_plus": n_ap}
                )
                b_pert_rows.append(
                    {"a": a, "b": b, "c": c, "n": n0, "n_b_minus": n_bm, "n_b_plus": n_bp}
                )
                pert_stats["c"].append(abs(count_iter(a, b, (c + 1) % b) - n0))
                pert_stats["c"].append(abs(count_iter(a, b, (c - 1) % b) - n0))
                pert_stats["a"].append(abs(n_ap - n0))
                pert_stats["a"].append(abs(n_am - n0))
                pert_stats["b"].append(abs(n_bp - n0))
                pert_stats["b"].append(abs(n_bm - n0))

    pert_summary = {}
    for k, diffs in pert_stats.items():
        pert_summary[k] = {
            "total": len(diffs),
            "nonzero": sum(1 for d in diffs if d > 0),
            "share_nonzero": sum(1 for d in diffs if d > 0) / len(diffs),
            "mean_abs_diff": sum(diffs) / len(diffs),
            "max_abs_diff": max(diffs),
        }

    out["task_7_2_2_a_table"] = a_pert_rows
    out["task_7_2_2_b_table"] = b_pert_rows
    out["task_7_2_2_summary"] = pert_summary

    # 7.2.3 10 выбранных точек (a, b, c): вычисление kappa_lab
    ten_points = [
        (2, 7, 4),    # N = 2
        (2, 7, 3),    # N = 0
        (3, 11, 1),   # N = 3
        (5, 13, 1),   # N = 4
        (2, 17, 1),   # N = 3
        (1, 17, 1),   # N = 17 (все y решения)
        (1, 17, 2),   # N = 0, но c-1 дает N = 17
        (16, 17, 1),  # a = -1 mod 17, N = 9
        (4, 15, 0),   # составной модуль, N = 0
        (3, 12, 9),   # составной модуль, N = 5
    ]
    ten_results = []
    for a, b, c in ten_points:
        n_p = count_iter(a, b, c)
        k_val, details = kappa_lab(a, b, c, count_iter)
        worst = max(details, key=lambda d: d["S"])
        ten_results.append(
            {
                "p": (a, b, c),
                "N": n_p,
                "kappa_lab": k_val,
                "worst_label": worst["label"],
                "worst_p_new": worst["p_new"],
                "worst_N_new": worst["n_new"],
                "worst_denom": worst["denom"],
                "details": details,
            }
        )
    out["task_7_2_3_ten_points"] = ten_results

    # 7.2.4 Минимум 3 точки с N(p)=0, где сдвиг одного параметра на 1 дает N(p') > 0
    zero_cases_candidates = [
        ((2, 7, 3), "c+1"),     # (2,7,3) N=0 -> (2,7,4) N=2
        ((3, 11, 2), "c+1"),    # (3,11,2) N=0 -> (3,11,3) N=2
        ((1, 17, 2), "c-1"),    # (1,17,2) N=0 -> (1,17,1) N=17
    ]
    zero_examples = []
    for p, target_label in zero_cases_candidates:
        n_p = count_iter(*p)
        if n_p != 0:
            continue
        for label, p_new in get_perturbations(*p):
            if label == target_label:
                n_new = count_iter(*p_new)
                if n_new > 0:
                    denom = relative_param_change(p, p_new)
                    s_val = sensitivity_from_values(p, p_new, n_p, n_new)
                    zero_examples.append(
                        {
                            "p": p,
                            "label": label,
                            "p_new": p_new,
                            "N_p": n_p,
                            "N_new": n_new,
                            "denom": denom,
                            "S_reg": s_val,
                        }
                    )
    out["task_7_2_4_zero_examples"] = zero_examples

    # 7.2.5 Мини-исследование при b <= 50
    # Предподсчитываем N(a, b, c) для всех b = 2..51 (51 нужен для возмущения b+1 при b=50)
    print("[7.2.5] Предподсчет таблицы N(a, b, c) для b = 2..51...")
    n_table = {}
    for b in range(2, 52):
        by_a = []
        for a in range(b):
            cnts = [0] * b
            val = 1
            for _ in range(b):
                cnts[val] += 1
                val = (val * a) % b
            by_a.append(cnts)
        n_table[b] = by_a

    # проверяем совпадение таблицы с count_iter
    for b_chk in [2, 7, 11, 25, 50]:
        for a_chk in {0, 1, min(2, b_chk - 1), b_chk - 1}:
            for c_chk in {0, 1, b_chk - 1}:
                assert n_table[b_chk][a_chk][c_chk] == count_iter(a_chk, b_chk, c_chk)

    total_points = 0
    cnt_n0 = 0
    cnt_n1 = 0
    cnt_nge2 = 0
    n_hist = {}

    max_kappa = -1.0
    max_kappa_points = []
    stable_examples_by_n = {}
    total_stable_6 = 0

    by_b_stats = []

    for b in range(2, 51):
        b_total = b * b
        b_unstable_pts = 0
        b_pert_total = 0
        b_pert_changed = 0

        for a in range(b):
            row_a = n_table[b][a]
            for c in range(b):
                total_points += 1
                n_p = row_a[c]
                n_hist[n_p] = n_hist.get(n_p, 0) + 1
                if n_p == 0:
                    cnt_n0 += 1
                elif n_p == 1:
                    cnt_n1 += 1
                else:
                    cnt_nge2 += 1

                p = (a, b, c)
                perts = get_perturbations(a, b, c)
                best_s = 0.0
                best_info = None
                any_change = False

                seen_neighbors = set()
                for label, (a2, b2, c2) in perts:
                    n_new = n_table[b2][a2][c2]
                    if (a2, b2, c2) not in seen_neighbors:
                        seen_neighbors.add((a2, b2, c2))
                        b_pert_total += 1
                        if n_new != n_p:
                            b_pert_changed += 1
                    if n_new != n_p:
                        any_change = True
                    s_val = sensitivity_from_values(p, (a2, b2, c2), n_p, n_new)
                    if s_val is not None and s_val > best_s:
                        best_s = s_val
                        best_info = (label, (a2, b2, c2), n_new, relative_param_change(p, (a2, b2, c2)))

                if any_change:
                    b_unstable_pts += 1
                elif len(perts) == 6:
                    total_stable_6 += 1
                    if n_p not in stable_examples_by_n:
                        stable_examples_by_n[n_p] = []
                    if len(stable_examples_by_n[n_p]) < 5:
                        stable_examples_by_n[n_p].append(p)

                if best_s > max_kappa + 1e-12:
                    max_kappa = best_s
                    max_kappa_points = [(p, n_p, best_s, best_info)]
                elif abs(best_s - max_kappa) <= 1e-12:
                    if len(max_kappa_points) < 10:
                        max_kappa_points.append((p, n_p, best_s, best_info))

        by_b_stats.append(
            {
                "b": b,
                "total_points": b_total,
                "unstable_points": b_unstable_pts,
                "share_unstable_points": b_unstable_pts / b_total,
                "share_changed_perturbations": b_pert_changed / b_pert_total,
            }
        )

    out["task_7_2_5_b50"] = {
        "total_points": total_points,
        "count_N_eq_0": cnt_n0,
        "count_N_eq_1": cnt_n1,
        "count_N_ge_2": cnt_nge2,
        "share_N_eq_0": cnt_n0 / total_points,
        "share_N_eq_1": cnt_n1 / total_points,
        "share_N_ge_2": cnt_nge2 / total_points,
        "max_kappa": max_kappa,
        "max_kappa_points": [
            {
                "p": item[0],
                "N": item[1],
                "kappa": item[2],
                "worst_label": item[3][0],
                "worst_p_new": item[3][1],
                "worst_N_new": item[3][2],
                "worst_denom": item[3][3],
            }
            for item in max_kappa_points
        ],
        "total_stable_6_perts": total_stable_6,
        "stable_examples_by_N": {str(k): v for k, v in sorted(stable_examples_by_n.items())},
        "n_histogram": {str(k): v for k, v in sorted(n_hist.items())},
        "by_b_stats": by_b_stats,
    }

    print(
        f"[7.2.5] Всего точек={total_points}, N=0: {cnt_n0}, N=1: {cnt_n1}, N>=2: {cnt_nge2}, "
        f"max_kappa={max_kappa:.2f}, max_pt={max_kappa_points[0]}"
    )
    print(f"[7.2.5] Полностью устойчивых точек (6 возмущений): {total_stable_6}, примеры={stable_examples_by_n}")

    # Гистограмма распределения N при b <= 50
    xs_all = list(range(0, max(n_hist.keys()) + 1))
    ys_all = [n_hist.get(x, 0) for x in xs_all]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    xs_zoom = list(range(0, 16))
    ys_zoom = [n_hist.get(x, 0) for x in xs_zoom]
    ax1.bar(xs_zoom, ys_zoom, color="tab:blue", edgecolor="#1f4e79", width=0.8)
    ax1.set_title("Распределение $N(a,b,c)$ ($0 \\leq N \\leq 15$)")
    ax1.set_xlabel("Число решений $N$")
    ax1.set_ylabel("Количество точек $(a, b, c)$")
    ax1.set_xticks(range(0, 16, 2))
    # подписи над N=0, 1, 2 без наезда на соседние столбцы
    ax1.text(0, ys_zoom[0] + 500, f"{ys_zoom[0]:,}".replace(",", " "), ha="center", va="bottom", fontsize=7.8)
    ax1.text(0.68, ys_zoom[1] + 550, f"{ys_zoom[1]:,}".replace(",", " "), ha="left", va="bottom", fontsize=7.4)
    ax1.text(2.05, ys_zoom[2] + 450, f"{ys_zoom[2]:,}".replace(",", " "), ha="left", va="bottom", fontsize=7.4)
    ax1.set_ylim(0, max(ys_zoom) * 1.13)

    xs_nz = [x for x, y in zip(xs_all, ys_all) if y > 0]
    ys_nz = [y for y in ys_all if y > 0]
    ax2.bar(xs_nz, ys_nz, color="tab:green", edgecolor="#1b5e20", width=0.8)
    ax2.set_yscale("log")
    ax2.set_title("Полный диапазон $N$ (лог. ось $y$)")
    ax2.set_xlabel("Число решений $N$")
    ax2.set_ylabel("Количество точек (лог. шкала)")
    ax2.set_xlim(-1, 52)
    fig.suptitle("Гистограмма распределения $N(a, b, c)$ для всех $2 \\leq b \\leq 50$", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "hist_N_b50.png"), bbox_inches="tight")
    plt.close(fig)

    # Доля точек с Delta N != 0 в зависимости от b
    bs_plot = [s["b"] for s in by_b_stats]
    share_pts = [s["share_unstable_points"] for s in by_b_stats]
    share_perts = [s["share_changed_perturbations"] for s in by_b_stats]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(
        bs_plot,
        share_pts,
        "o-",
        linewidth=1.8,
        markersize=4,
        color="tab:red",
        label="Доля точек $(a, c)$ с хотя бы одним $\\Delta N \\neq 0$ ($\\kappa_{\\mathrm{lab}} > 0$)",
    )
    ax.plot(
        bs_plot,
        share_perts,
        "s--",
        linewidth=1.6,
        markersize=3.8,
        color="tab:blue",
        label="Доля всех возмущений $p' \\in U(p)$ с $\\Delta N \\neq 0$",
    )
    ax.set_xlabel("Модуль $b$")
    ax.set_ylabel("Доля")
    ax.set_title("Зависимость доли неустойчивых точек ($\\Delta N \\neq 0$) от модуля $b$")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(1, 51)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "unstable_share_b50.png"))
    plt.close(fig)

    return out


def run_section_8():
    """Раздел 8: Разреженная модель (k = 500)."""
    out = {}

    # 8.3.1 Проверка совпадения ответов всех трех реализаций при b <= 10^5
    check_cases = [
        (2, 1000, 1),
        (3, 1000, 1),
        (5, 10000, 1),
        (2, 10000, 0),
        (0, 10000, 0),
        (1, 50000, 1),
        (2, 100000, 1),
        (3, 100000, 1),
    ]
    checks = []
    for a, b, c in check_cases:
        v1 = count_sp_naive(a, b, c)
        v2 = count_sp_fastpow(a, b, c)
        v3 = count_sp_iter(a, b, c)
        assert v1 == v2 == v3, f"Sparse mismatch on {(a, b, c)}: {v1}, {v2}, {v3}"
        checks.append({"a": a, "b": b, "c": c, "naive": v1, "fastpow": v2, "iter": v3})
    out["task_8_3_1_checks"] = checks
    print(f"[8.3.1] Проверено {len(checks)} точек до b=10^5 - все три реализации совпали.")

    # 8.3.2 Замеры времени на b in {10^3, 10^5, 10^7, 10^9, 10^12, 10^15}, k=500
    bs_sp = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
    a, c = 2, 1
    timing_rows = []
    t_naive_ref = None  # (b, t)
    t_iter_ref = None   # (b, t)

    for b in bs_sp:
        row = {"b": b}

        # fastpow всегда быстрый
        t_fp = measure_time(count_sp_fastpow, a, b, c, min_total_sec=0.02, trials=5)
        row["fastpow"] = {"measured": True, "sec": t_fp}

        # naive: оцениваем по последнему замеру (линейно по b при фиксированном k=500)
        if t_naive_ref is not None and t_naive_ref[1] * (b / t_naive_ref[0]) > 60.0:
            est = t_naive_ref[1] * (b / t_naive_ref[0])
            row["naive"] = {"measured": False, "extrap_sec": est}
        else:
            t_nv = measure_time(count_sp_naive, a, b, c, min_total_sec=0.02, trials=3)
            row["naive"] = {"measured": True, "sec": t_nv}
            t_naive_ref = (b, t_nv)

        # iter: линейно по b
        if t_iter_ref is not None and t_iter_ref[1] * (b / t_iter_ref[0]) > 60.0:
            est = t_iter_ref[1] * (b / t_iter_ref[0])
            row["iter"] = {"measured": False, "extrap_sec": est}
        else:
            t_it = measure_time(count_sp_iter, a, b, c, min_total_sec=0.02, trials=3)
            row["iter"] = {"measured": True, "sec": t_it}
            t_iter_ref = (b, t_it)

        timing_rows.append(row)
        nv_str = f"{row['naive']['sec']:.5f}s" if row["naive"]["measured"] else f"не выполнять (~{row['naive']['extrap_sec']:.2e}s)"
        it_str = f"{row['iter']['sec']:.5f}s" if row["iter"]["measured"] else f"не выполнять (~{row['iter']['extrap_sec']:.2e}s)"
        print(f"[8.3.2] b={b:16d}: naive={nv_str}, fastpow={t_fp:.6f}s, iter={it_str}")

    out["task_8_3_2_timing"] = timing_rows

    # График разреженной модели (log-log с порогом 60 с)
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    b_nv_m = [r["b"] for r in timing_rows if r["naive"]["measured"]]
    t_nv_m = [r["naive"]["sec"] for r in timing_rows if r["naive"]["measured"]]
    b_nv_e = [b_nv_m[-1]] + [r["b"] for r in timing_rows if not r["naive"]["measured"]]
    t_nv_e = [t_nv_m[-1]] + [r["naive"]["extrap_sec"] for r in timing_rows if not r["naive"]["measured"]]

    b_it_m = [r["b"] for r in timing_rows if r["iter"]["measured"]]
    t_it_m = [r["iter"]["sec"] for r in timing_rows if r["iter"]["measured"]]
    b_it_e = [b_it_m[-1]] + [r["b"] for r in timing_rows if not r["iter"]["measured"]]
    t_it_e = [t_it_m[-1]] + [r["iter"]["extrap_sec"] for r in timing_rows if not r["iter"]["measured"]]

    b_fp = [r["b"] for r in timing_rows]
    t_fp_vals = [r["fastpow"]["sec"] for r in timing_rows]

    ax.loglog(b_nv_m, t_nv_m, "o-", color="tab:red", linewidth=2, markersize=6, label="count_sp_naive (замер)")
    ax.loglog(b_nv_e, t_nv_e, "o--", color="tab:red", alpha=0.55, linewidth=1.4, markersize=4, label="count_sp_naive (экстраполяция)")
    ax.loglog(b_it_m, t_it_m, "^-", color="tab:green", linewidth=2, markersize=6, label="count_sp_iter (замер)")
    ax.loglog(b_it_e, t_it_e, "^--", color="tab:green", alpha=0.55, linewidth=1.4, markersize=4, label="count_sp_iter (экстраполяция)")
    ax.loglog(b_fp, t_fp_vals, "s-", color="tab:blue", linewidth=2.2, markersize=6, label="count_sp_fastpow (замер)")
    ax.axhline(60.0, color="tab:purple", linestyle=":", linewidth=1.5, label='порог 60 с ("не выполнять")')

    ax.set_xlabel("Модуль $b$ (логарифмическая шкала)")
    ax.set_ylabel("Время выполнения, с (логарифмическая шкала)")
    ax.set_title("Время работы реализаций разреженной модели ($k = 500, a = 2, c = 1$)")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "timing_sparse.png"))
    plt.close(fig)

    # 8.3.3 kappa_lab для b in {10^6, 10^9, 10^12} по разреженной модели
    sp_kappa_rows = []
    test_ac = [(2, 1), (3, 1), (2, 0), (1, 1), (1, 2)]
    for b in [10**6, 10**9, 10**12]:
        for a_t, c_t in test_ac:
            n_p = count_sp_fastpow(a_t, b, c_t)
            k_val, details = kappa_lab(a_t, b, c_t, count_sp_fastpow)
            worst = max(details, key=lambda d: d["S"])
            sp_kappa_rows.append(
                {
                    "b": b,
                    "a": a_t,
                    "c": c_t,
                    "N_sp": n_p,
                    "kappa_lab": k_val,
                    "worst_label": worst["label"],
                    "worst_N_new": worst["n_new"],
                    "details": details,
                }
            )
    out["task_8_3_3_kappa"] = sp_kappa_rows
    for r in sp_kappa_rows:
        print(
            f"[8.3.3] b=10^{int(math.log10(r['b']))}, (a,c)=({r['a']},{r['c']}): "
            f"N_sp={r['N_sp']}, kappa_lab={r['kappa_lab']:.4g} (worst={r['worst_label']} -> N'={r['worst_N_new']})"
        )

    # 8.3.4 Проверка N_sp(a, 10^12, 1) для разных a (включая a=1 и a=b-1)
    b12 = 10**12
    ys_b12 = build_sparse_y(b12, SPARSE_K)
    even_count_b12 = sum(1 for y in ys_b12 if y % 2 == 0)

    a_checks = [0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 13, 17, 100, 1234567, b12 - 1]
    task_8_3_4 = {
        "b": b12,
        "k": SPARSE_K,
        "y0": ys_b12[0],
        "even_y_count": even_count_b12,
        "values": [],
    }
    for a_val in a_checks:
        n_sp = count_sp_fastpow(a_val, b12, 1)
        task_8_3_4["values"].append({"a": a_val, "gcd_a_10": math.gcd(a_val, 10), "N_sp": n_sp})
    out["task_8_3_4"] = task_8_3_4
    print(f"[8.3.4] N_sp(a, 10^12, 1): {task_8_3_4['values']}")

    return out


def main():
    all_results = {
        "section_6_1": run_section_6_1(),
        "section_6_2": run_section_6_2(),
        "section_7_2": run_section_7_2(),
        "section_8": run_section_8(),
    }
    out_path = os.path.join(RES_DIR, "lab1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nРезультаты сохранены в {out_path}")


if __name__ == "__main__":
    main()
