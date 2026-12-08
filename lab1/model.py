# Подсчет числа решений a^y = c (mod b), чувствительность и оценка kappa_lab.

SPARSE_K = 500


def count_naive(a: int, b: int, c: int) -> int:
    # для каждого y считаем a^y mod b через y умножений
    a %= b
    c %= b
    cnt = 0
    for y in range(b):
        val = 1  # при y = 0 получаем 1 (0^0 = 1)
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            cnt += 1
    return cnt


def count_fastpow(a: int, b: int, c: int) -> int:
    a %= b
    c %= b
    cnt = 0
    for y in range(b):
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_iter(a: int, b: int, c: int) -> int:
    a %= b
    c %= b
    cnt = 0
    val = 1
    for _ in range(b):
        if val == c:
            cnt += 1
        val = (val * a) % b
    return cnt


def build_sparse_y(b, k=SPARSE_K):
    ys = set()
    for i in range(k):
        ys.add((i * (b - 1)) // (k - 1))
    return sorted(ys)


def count_sp_naive(a: int, b: int, c: int) -> int:
    a %= b
    c %= b
    ys = build_sparse_y(b, SPARSE_K)
    cnt = 0
    for y in ys:
        val = 1
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            cnt += 1
    return cnt


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    a %= b
    c %= b
    ys = build_sparse_y(b, SPARSE_K)
    cnt = 0
    for y in ys:
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_sp_iter(a: int, b: int, c: int) -> int:
    a %= b
    c %= b
    ys_set = set(build_sparse_y(b, SPARSE_K))
    cnt = 0
    val = 1
    for y in range(b):
        if y in ys_set and val == c:
            cnt += 1
        val = (val * a) % b
    return cnt


def get_perturbations(a, b, c):
    # сдвиги одного параметра на +-1
    res = [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
        ("b+1", (a % (b + 1), b + 1, c % (b + 1))),
    ]
    if b - 1 >= 2:
        res.append(("b-1", (a % (b - 1), b - 1, c % (b - 1))))
    return res


def relative_param_change(p, p_new):
    return max(abs(p_new[i] - p[i]) / max(abs(p[i]), 1) for i in range(3))


def sensitivity_from_values(p, p_new, n_p, n_new):
    denom = relative_param_change(p, p_new)
    if denom == 0.0:
        return None
    numer = abs(n_new - n_p) / max(n_p, 1)
    return numer / denom


def sensitivity(p, p_new, count_fn=count_iter):
    n_p = count_fn(*p)
    n_new = count_fn(*p_new)
    return sensitivity_from_values(p, p_new, n_p, n_new)


def kappa_lab(a, b, c, count_fn=count_iter):
    p = (a, b, c)
    n_p = count_fn(a, b, c)
    best = 0.0
    details = []
    for label, p_new in get_perturbations(a, b, c):
        n_new = count_fn(*p_new)
        s_val = sensitivity_from_values(p, p_new, n_p, n_new)
        if s_val is None:
            continue
        details.append(
            {
                "label": label,
                "p_new": p_new,
                "n_new": n_new,
                "delta_n": n_new - n_p,
                "denom": relative_param_change(p, p_new),
                "S": s_val,
            }
        )
        if s_val > best:
            best = s_val
    return best, details
