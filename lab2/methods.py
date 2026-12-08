# Методы одномерной минимизации без производной:
# grid_search, dichotomy, golden_section, fibonacci_search, brent_search.

import math
import sys

PHI = (math.sqrt(5.0) - 1.0) / 2.0
RESPHI = 1.0 - PHI


def make_eval_counter(f):
    cache = {}
    count = 0

    def eval_f(x):
        nonlocal count
        x_val = float(x)
        if x_val in cache:
            return cache[x_val]
        y_val = float(f(x_val))
        cache[x_val] = y_val
        count += 1
        return y_val

    def get_count():
        return count

    def is_cached(x):
        return float(x) in cache

    return eval_f, get_count, is_cached


def build_fib_numbers(min_value):
    if not math.isfinite(min_value):
        raise ValueError("Слишком малое eps_x")
    fibs = [1, 1]
    while fibs[-1] <= min_value:
        fibs.append(fibs[-1] + fibs[-2])
    return fibs


def build_fib_of_len(n):
    fibs = [1, 1]
    while len(fibs) <= n:
        fibs.append(fibs[-1] + fibs[-2])
    return fibs[: n + 1]


def grid_search(f, a, b, eps_x=None, budget=None, max_evals_limit=100_000):
    a = float(a)
    b = float(b)
    if a >= b:
        raise ValueError("Нужно a < b")
    L0 = b - a

    if budget is not None:
        if budget < 3:
            raise ValueError("Бюджет должен быть не меньше 3")
        m_intervals = max(1, budget - 2)
        n_nodes = m_intervals + 1
        stop_reason = "budget"
    elif eps_x is not None:
        if eps_x <= 0:
            raise ValueError("eps_x должно быть положительным")
        m_intervals = max(1, math.ceil(L0 / eps_x))
        n_nodes = m_intervals + 1
        if n_nodes + 1 > max_evals_limit:
            return {
                "method": "grid",
                "x_hat": None,
                "f_hat": None,
                "interval": (a, b),
                "length": L0,
                "iterations": 0,
                "nf": None,
                "theoretical_nodes": n_nodes,
                "stop_reason": "limit_exceeded",
                "history": [],
            }
        stop_reason = "tolerance"
    else:
        raise ValueError("Нужно задать eps_x или budget")

    eval_f, get_count, _ = make_eval_counter(f)

    # сначала считаем значения на концах
    fa = eval_f(a)
    fb = eval_f(b)

    h = L0 / m_intervals
    xs = [a + i * h for i in range(m_intervals)] + [b]

    # Защита от схлопывания соседних узлов из-за ограниченной точности float64
    if any(xs[i] >= xs[i + 1] for i in range(n_nodes - 1)):
        x_hat = 0.5 * (a + b)
        f_hat = eval_f(x_hat)
        return {
            "method": "grid",
            "x_hat": x_hat,
            "f_hat": f_hat,
            "interval": (a, b),
            "length": L0,
            "iterations": 0,
            "nf": get_count(),
            "theoretical_nodes": n_nodes,
            "stop_reason": "rounding",
            "history": [],
        }
    fs = [0.0] * n_nodes
    fs[0] = fa
    fs[-1] = fb
    for i in range(1, m_intervals):
        fs[i] = eval_f(xs[i])

    # Ищем первый узел с минимальным значением
    best_idx = 0
    best_val = fs[0]
    for i in range(1, n_nodes):
        if fs[i] < best_val:
            best_val = fs[i]
            best_idx = i

    if best_idx == 0:
        a_res, b_res = xs[0], xs[1]
        x_hat = 0.5 * (a_res + b_res)
    elif best_idx == n_nodes - 1:
        a_res, b_res = xs[-2], xs[-1]
        x_hat = 0.5 * (a_res + b_res)
    else:
        a_res, b_res = xs[best_idx - 1], xs[best_idx + 1]
        # на равномерной сетке середина [x_{i-1}, x_{i+1}] совпадает с x_i
        x_hat = xs[best_idx]

    f_hat = eval_f(x_hat)

    # Проверяем реальное выполнение точности (с учетом погрешности float64 на шаге h)
    if budget is None and (b_res - a_res) > 2.0 * eps_x * (1.0 + 1e-9):
        stop_reason = "rounding"

    return {
        "method": "grid",
        "x_hat": x_hat,
        "f_hat": f_hat,
        "interval": (a_res, b_res),
        "length": b_res - a_res,
        "iterations": 1,
        "nf": get_count(),
        "theoretical_nodes": n_nodes,
        "stop_reason": stop_reason,
        "history": [
            {
                "k": 0,
                "a": a,
                "b": b,
                "L": L0,
                "c": None,
                "d": None,
                "a_new": a_res,
                "b_new": b_res,
                "L_new": b_res - a_res,
            }
        ],
    }


def dichotomy(f, a, b, eps_x=None, budget=None, delta=None, max_iter=10_000):
    a = float(a)
    b = float(b)
    if a >= b:
        raise ValueError("Нужно a < b")
    if eps_x is None and budget is None:
        raise ValueError("Нужно задать eps_x или budget")
    if eps_x is not None and eps_x <= 0:
        raise ValueError("eps_x должно быть положительным")
    if budget is not None and budget < 3:
        raise ValueError("Бюджет должен быть не меньше 3")

    if delta is None:
        if eps_x is not None:
            delta = 0.5 * eps_x
        else:
            delta = 1e-9 * (b - a)

    eval_f, get_count, is_cached = make_eval_counter(f)
    eval_f(a)
    eval_f(b)

    history = []
    iterations = 0
    stop_reason = "max_iter"

    for k in range(max_iter):
        L = b - a
        if eps_x is not None and L <= 2.0 * eps_x:
            stop_reason = "tolerance"
            break

        if L <= delta:
            stop_reason = "rounding"
            break

        mid = 0.5 * (a + b)
        c = mid - 0.5 * delta
        d = mid + 0.5 * delta

        # Защита от потери точности (совпадение пробных точек или выход на границы)
        if not (a < c < d < b):
            stop_reason = "rounding"
            break

        # Проверяем бюджет: резервируем 1 вычисление под финальную точку f(x_hat)
        if budget is not None:
            need = (0 if is_cached(c) else 1) + (0 if is_cached(d) else 1)
            if get_count() + need > budget - 1:
                stop_reason = "budget"
                break

        fc = eval_f(c)
        fd = eval_f(d)

        if fc <= fd:
            a_new, b_new = a, d
            branch = "left"
        else:
            a_new, b_new = c, b
            branch = "right"

        L_new = b_new - a_new
        if L_new >= L:
            stop_reason = "rounding"
            break

        history.append(
            {
                "k": k,
                "a": a,
                "b": b,
                "L": L,
                "c": c,
                "d": d,
                "fc": fc,
                "fd": fd,
                "branch": branch,
                "a_new": a_new,
                "b_new": b_new,
                "L_new": L_new,
            }
        )
        a, b = a_new, b_new
        iterations += 1

    if stop_reason == "max_iter" and eps_x is not None and (b - a) <= 2.0 * eps_x:
        stop_reason = "tolerance"

    x_hat = 0.5 * (a + b)
    f_hat = eval_f(x_hat)

    return {
        "method": "dichotomy",
        "x_hat": x_hat,
        "f_hat": f_hat,
        "interval": (a, b),
        "length": b - a,
        "iterations": iterations,
        "nf": get_count(),
        "delta": delta,
        "stop_reason": stop_reason,
        "history": history,
    }


def golden_section(f, a, b, eps_x=None, budget=None, max_iter=10_000):
    a = float(a)
    b = float(b)
    if a >= b:
        raise ValueError("Нужно a < b")
    if eps_x is None and budget is None:
        raise ValueError("Нужно задать eps_x или budget")
    if eps_x is not None and eps_x <= 0:
        raise ValueError("eps_x должно быть положительным")
    if budget is not None and budget < 3:
        raise ValueError("Бюджет должен быть не меньше 3")

    eval_f, get_count, is_cached = make_eval_counter(f)
    eval_f(a)
    eval_f(b)

    history = []
    iterations = 0
    stop_reason = "max_iter"

    c = None
    d = None
    fc = None
    fd = None

    for k in range(max_iter):
        L = b - a
        if eps_x is not None and L <= 2.0 * eps_x:
            stop_reason = "tolerance"
            break

        if c is None and d is None:
            c = b - PHI * L
            d = a + PHI * L
            if not (a < c < d < b):
                stop_reason = "rounding"
                break
            if budget is not None:
                need = (0 if is_cached(c) else 1) + (0 if is_cached(d) else 1)
                if get_count() + need > budget - 1:
                    stop_reason = "budget"
                    break
            fc = eval_f(c)
            fd = eval_f(d)
        elif c is None:
            c = b - PHI * L
            if not (a < c < d < b):
                stop_reason = "rounding"
                break
            if budget is not None:
                need = 0 if is_cached(c) else 1
                if get_count() + need > budget - 1:
                    stop_reason = "budget"
                    break
            fc = eval_f(c)
        elif d is None:
            d = a + PHI * L
            if not (a < c < d < b):
                stop_reason = "rounding"
                break
            if budget is not None:
                need = 0 if is_cached(d) else 1
                if get_count() + need > budget - 1:
                    stop_reason = "budget"
                    break
            fd = eval_f(d)

        if fc <= fd:
            a_new, b_new = a, d
            branch = "left"
            next_c, next_fc = None, None
            next_d, next_fd = c, fc
        else:
            a_new, b_new = c, b
            branch = "right"
            next_c, next_fc = d, fd
            next_d, next_fd = None, None

        L_new = b_new - a_new
        if L_new >= L:
            stop_reason = "rounding"
            break

        history.append(
            {
                "k": k,
                "a": a,
                "b": b,
                "L": L,
                "c": c,
                "d": d,
                "fc": fc,
                "fd": fd,
                "branch": branch,
                "a_new": a_new,
                "b_new": b_new,
                "L_new": L_new,
            }
        )
        a, b = a_new, b_new
        c, fc, d, fd = next_c, next_fc, next_d, next_fd
        iterations += 1

    if stop_reason == "max_iter" and eps_x is not None and (b - a) <= 2.0 * eps_x:
        stop_reason = "tolerance"

    x_hat = 0.5 * (a + b)
    f_hat = eval_f(x_hat)

    return {
        "method": "golden",
        "x_hat": x_hat,
        "f_hat": f_hat,
        "interval": (a, b),
        "length": b - a,
        "iterations": iterations,
        "nf": get_count(),
        "stop_reason": stop_reason,
        "history": history,
    }


def fibonacci_search(f, a, b, eps_x=None, budget=None):
    # нумерация F_0=1, F_1=1, F_2=2, ...
    a = float(a)
    b = float(b)
    if a >= b:
        raise ValueError("Нужно a < b")
    L0 = b - a
    if eps_x is None and budget is None:
        raise ValueError("Нужно задать eps_x или budget")
    if eps_x is not None and eps_x <= 0:
        raise ValueError("eps_x должно быть положительным")
    if budget is not None and budget < 3:
        raise ValueError("Бюджет должен быть не меньше 3")

    eval_f, get_count, is_cached = make_eval_counter(f)
    eval_f(a)
    eval_f(b)

    if budget is not None:
        n = budget - 3
        if n < 2:
            x_hat = 0.5 * (a + b)
            f_hat = eval_f(x_hat)
            return {
                "method": "fibonacci",
                "x_hat": x_hat,
                "f_hat": f_hat,
                "interval": (a, b),
                "length": b - a,
                "iterations": 0,
                "nf": get_count(),
                "fib_n": n,
                "stop_reason": "budget",
                "history": [],
            }
        fibs = build_fib_of_len(n)
    else:
        if L0 <= 2.0 * eps_x:
            x_hat = 0.5 * (a + b)
            f_hat = eval_f(x_hat)
            return {
                "method": "fibonacci",
                "x_hat": x_hat,
                "f_hat": f_hat,
                "interval": (a, b),
                "length": b - a,
                "iterations": 0,
                "nf": get_count(),
                "fib_n": 0,
                "stop_reason": "tolerance",
                "history": [],
            }
        fibs = build_fib_numbers(L0 / (2.0 * eps_x))
        n = len(fibs) - 1
        if n < 2:
            fibs = build_fib_of_len(2)
            n = 2

    history = []
    iterations = 0
    stop_reason = "budget" if budget is not None else "tolerance"

    c = None
    d = None
    fc = None
    fd = None

    # Всего n - 1 итераций: k = 0, 1, ..., n - 2 (последняя k = n - 2 особая)
    for k in range(n - 1):
        L = b - a
        m = n - k  # текущее число Фибоначчи F_m >= F_2 = 2

        if k < n - 2:
            # Обычный шаг Фибоначчи: m >= 3
            if c is None and d is None:
                c = a + (fibs[m - 2] / fibs[m]) * L
                d = a + (fibs[m - 1] / fibs[m]) * L
                if not (a < c < d < b):
                    stop_reason = "rounding"
                    break
                if budget is not None:
                    need = (0 if is_cached(c) else 1) + (0 if is_cached(d) else 1)
                    if get_count() + need > budget - 1:
                        stop_reason = "budget"
                        break
                fc = eval_f(c)
                fd = eval_f(d)
            elif c is None:
                c = a + (fibs[m - 2] / fibs[m]) * L
                if not (a < c < d < b):
                    stop_reason = "rounding"
                    break
                if budget is not None:
                    need = 0 if is_cached(c) else 1
                    if get_count() + need > budget - 1:
                        stop_reason = "budget"
                        break
                fc = eval_f(c)
            elif d is None:
                d = a + (fibs[m - 1] / fibs[m]) * L
                if not (a < c < d < b):
                    stop_reason = "rounding"
                    break
                if budget is not None:
                    need = 0 if is_cached(d) else 1
                    if get_count() + need > budget - 1:
                        stop_reason = "budget"
                        break
                fd = eval_f(d)

            if fc <= fd:
                a_new, b_new = a, d
                branch = "left"
                next_c, next_fc = None, None
                next_d, next_fd = c, fc
            else:
                a_new, b_new = c, b
                branch = "right"
                next_c, next_fc = d, fd
                next_d, next_fd = None, None
        else:
            # Последний шаг (m = 2): известная точка лежит в середине [a, b].
            # Вторую точку смещаем на малое eta, чтобы различить половины.
            known_x = c if c is not None else (d if d is not None else 0.5 * (a + b))
            known_f = fc if c is not None else (fd if d is not None else None)
            if known_f is None:
                if budget is not None and get_count() + (0 if is_cached(known_x) else 1) > budget - 1:
                    stop_reason = "budget"
                    break
                known_f = eval_f(known_x)

            if eps_x is not None:
                margin = max(0.0, 2.0 * eps_x - 0.5 * L)
                eta = min(0.01 * L, 0.5 * margin) if margin > 0 else 1e-6 * L
            else:
                eta = 0.01 * L

            # чтобы точки не совпали в float64
            min_step = 1e-12 * max(1.0, abs(known_x))
            eta = max(eta, min_step)

            if known_x + eta < b:
                c_last, fc_last = known_x, known_f
                d_last = known_x + eta
                if not (a < c_last < d_last < b):
                    stop_reason = "rounding"
                    break
                if budget is not None and get_count() + (0 if is_cached(d_last) else 1) > budget - 1:
                    stop_reason = "budget"
                    break
                fd_last = eval_f(d_last)
            else:
                d_last, fd_last = known_x, known_f
                c_last = known_x - eta
                if not (a < c_last < d_last < b):
                    stop_reason = "rounding"
                    break
                if budget is not None and get_count() + (0 if is_cached(c_last) else 1) > budget - 1:
                    stop_reason = "budget"
                    break
                fc_last = eval_f(c_last)

            c, fc, d, fd = c_last, fc_last, d_last, fd_last
            if fc <= fd:
                a_new, b_new = a, d
                branch = "left"
            else:
                a_new, b_new = c, b
                branch = "right"
            next_c = next_fc = next_d = next_fd = None

        L_new = b_new - a_new
        if L_new >= L:
            stop_reason = "rounding"
            break

        history.append(
            {
                "k": k,
                "a": a,
                "b": b,
                "L": L,
                "c": c,
                "d": d,
                "fc": fc,
                "fd": fd,
                "branch": branch,
                "a_new": a_new,
                "b_new": b_new,
                "L_new": L_new,
                "is_last_step": (k == n - 2),
            }
        )
        a, b = a_new, b_new
        c, fc, d, fd = next_c, next_fc, next_d, next_fd
        iterations += 1

    # проверка достижения точности после последнего шага
    if budget is None and stop_reason == "tolerance" and (b - a) > 2.0 * eps_x * (1.0 + 1e-12):
        stop_reason = "rounding"

    x_hat = 0.5 * (a + b)
    f_hat = eval_f(x_hat)

    return {
        "method": "fibonacci",
        "x_hat": x_hat,
        "f_hat": f_hat,
        "interval": (a, b),
        "length": b - a,
        "iterations": iterations,
        "nf": get_count(),
        "fib_n": n,
        "stop_reason": stop_reason,
        "history": history,
    }


def brent_search(f, a, b, eps_x=1e-6, stop_mode="brent", max_iter=500):
    # stop_mode: 'brent' (стандартный критерий) или 'interval' (b - a <= 2*eps_x)
    a = float(a)
    b = float(b)
    if a >= b:
        raise ValueError("Нужно a < b")
    if eps_x <= 0:
        raise ValueError("eps_x должно быть положительным")
    eval_f, get_count, _ = make_eval_counter(f)

    eval_f(a)
    eval_f(b)

    sqrt_eps = math.sqrt(sys.float_info.epsilon)

    x = w = v = a + RESPHI * (b - a)
    fx = fw = fv = eval_f(x)

    d = 0.0
    e = 0.0

    history = []
    iterations = 0
    stop_reason = "max_iter"

    for k in range(max_iter):
        L = b - a
        xm = 0.5 * (a + b)
        # для режима 'interval' берем c0 = 0.25, чтобы отступы от границ не мешали сжимать отрезок до 2*eps_x
        if stop_mode == "brent":
            tol1 = sqrt_eps * abs(x) + 0.5 * eps_x
        else:
            tol1 = sqrt_eps * abs(x) + 0.25 * eps_x
        tol2 = 2.0 * tol1

        if stop_mode == "brent":
            if abs(x - xm) <= tol2 - 0.5 * L:
                stop_reason = "tolerance_brent"
                break
        elif stop_mode == "interval":
            if L <= 2.0 * eps_x:
                stop_reason = "tolerance_interval"
                break
        else:
            raise ValueError("Неизвестный stop_mode")

        use_parabolic = False

        # пробуем параболу, если |e| > tol1 и x, w, v различны
        if abs(e) > tol1 and x != w and x != v and w != v:
            r_tmp = (x - w) * (fx - fv)
            q_den = (x - v) * (fx - fw)
            # Коэффициент при (t - x)^2 в интерполяционном многочлене:
            # A = (q_den - r_tmp) / ((w - x) * (v - x) * (w - v))
            denom_A = (w - x) * (v - x) * (w - v)
            coeff_A = (q_den - r_tmp) / denom_A if denom_A != 0.0 else 0.0

            p_num = (x - v) * q_den - (x - w) * r_tmp
            q_step = 2.0 * (q_den - r_tmp)
            if q_step > 0.0:
                p_num = -p_num
            else:
                q_step = -q_step

            # проверяем: ветви вверх (coeff_A > 0), шаг уменьшается и попадает в (a, b)
            etemp = e
            if (
                coeff_A > 0.0
                and q_step > 0.0
                and abs(p_num) < abs(0.5 * q_step * etemp)
                and p_num > q_step * (a - x)
                and p_num < q_step * (b - x)
            ):
                d_cand = p_num / q_step
                u_cand = x + d_cand
                if (u_cand - a) < tol2 or (b - u_cand) < tol2:
                    d_cand = tol1 if x < xm else -tol1
                e = d
                d = d_cand
                use_parabolic = True

        if use_parabolic:
            step_type = "parabolic"
        else:
            # резервный шаг золотого сечения в большую часть отрезка
            e = (b - x) if x < xm else (a - x)
            d = RESPHI * e
            step_type = "golden"

        # Защита от совпадения новой точки u с x
        if abs(d) >= tol1:
            u = x + d
        else:
            u = x + (tol1 if d >= 0.0 else -tol1)

        if not (a < u < b):
            stop_reason = "rounding"
            break

        fu = eval_f(u)

        a_old, b_old = a, b
        # Обновляем границы интервала и тройку точек (x, w, v)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu

        if (b - a) >= (b_old - a_old):
            stop_reason = "rounding"
            break

        history.append(
            {
                "k": k,
                "a": a_old,
                "b": b_old,
                "L": b_old - a_old,
                "u": u,
                "fu": fu,
                "x_best": x,
                "step_type": step_type,
                "a_new": a,
                "b_new": b,
                "L_new": b - a,
            }
        )
        iterations += 1

    if stop_mode == "brent":
        x_hat = x
        f_hat = fx  # уже вычислено
    else:
        x_hat = 0.5 * (a + b)
        f_hat = eval_f(x_hat)

    parabolic_steps = sum(1 for h in history if h["step_type"] == "parabolic")
    golden_steps = sum(1 for h in history if h["step_type"] == "golden")

    return {
        "method": f"brent_{stop_mode}",
        "x_hat": x_hat,
        "f_hat": f_hat,
        "x_best": x,
        "x_mid": 0.5 * (a + b),
        "interval": (a, b),
        "length": b - a,
        "iterations": iterations,
        "nf": get_count(),
        "parabolic_steps": parabolic_steps,
        "golden_steps": golden_steps,
        "stop_reason": stop_reason,
        "history": history,
    }
