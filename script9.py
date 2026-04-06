import math
import numpy as np
import matplotlib.pyplot as plt

def f(x: float) -> float:
    return 50.0 + 20.0 * math.sin(math.pi * x / 12.0) + 5.0 * math.exp(-0.2 * (x - 12.0) ** 2)


# Межі інтегрування
A = 0.0
B = 24.0

# Задана точність
EPS_TARGET = 1e-12

# Діапазон N для дослідження
N_MIN = 10
N_MAX = 1000



def exact_integral(a: float = A, b: float = B) -> float:
    term1 = 50.0 * (b - a)

    term2 = -(240.0 / math.pi) * (
        math.cos(math.pi * b / 12.0) - math.cos(math.pi * a / 12.0)
    )

    s = math.sqrt(0.2)
    term3 = 5.0 * math.sqrt(math.pi / 0.2) * 0.5 * (
        math.erf(s * (b - 12.0)) - math.erf(s * (a - 12.0))
    )

    return term1 + term2 + term3



def simpson_composite(n: int, a: float = A, b: float = B) -> float:
    if n <= 0 or n % 2 != 0:
        raise ValueError("Для формули Сімпсона N має бути додатним і парним.")

    h = (b - a) / n

    s = f(a) + f(b)
    odd_sum = 0.0
    even_sum = 0.0

    for i in range(1, n):
        fi = f(a + i * h)
        if i % 2 == 0:
            even_sum += fi
        else:
            odd_sum += fi

    return (h / 3.0) * (s + 4.0 * odd_sum + 2.0 * even_sum)

def find_n_opt(i_exact: float, eps: float = EPS_TARGET):
    results = []

    for n in range(N_MIN, N_MAX + 1):
        if n % 2 != 0:
            continue

        i_n = simpson_composite(n)
        err = abs(i_n - i_exact)
        results.append((n, i_n, err))

    n_opt = None
    i_opt = None
    eps_opt = None

    for n, i_n, err in results:
        if err <= eps:
            n_opt = n
            i_opt = i_n
            eps_opt = err
            break

    return results, n_opt, i_opt, eps_opt

def choose_n0(n_opt: int):
    if n_opt is None:
        raise ValueError("Nopt не знайдено.")

    limit = n_opt / 10.0
    candidates = [n for n in range(8, N_MAX + 1, 8) if n < limit]

    if candidates:
        return candidates[-1], False
    return 8, True


def runge_romberg(i_n0: float, i_n0_half: float) -> float:
    return i_n0 + (i_n0 - i_n0_half) / 15.0

def aitken_method(i_n0: float, i_n0_half: float, i_n0_quarter: float):
    denominator = 2.0 * i_n0_half - (i_n0 + i_n0_quarter)
    if abs(denominator) < 1e-30:
        raise ZeroDivisionError("Неможливо обчислити IE: знаменник занадто малий.")

    i_e = (i_n0_half ** 2 - i_n0 * i_n0_quarter) / denominator

    ratio_num = i_n0_quarter - i_n0_half
    ratio_den = i_n0_half - i_n0

    if abs(ratio_den) < 1e-30:
        raise ZeroDivisionError("Неможливо обчислити порядок p: знаменник занадто малий.")

    p = math.log(abs(ratio_num / ratio_den)) / math.log(2.0)
    return i_e, p

def adaptive_simpson(delta: float, a: float = A, b: float = B):
    cache = {}
    eval_count = 0

    def f_cached(x: float) -> float:
        nonlocal eval_count
        key = round(x, 15)
        if key not in cache:
            cache[key] = f(x)
            eval_count += 1
        return cache[key]

    def simpson_one_interval(x0: float, x1: float, y0=None, y1=None, ym=None):
        xm = (x0 + x1) / 2.0

        if y0 is None:
            y0 = f_cached(x0)
        if y1 is None:
            y1 = f_cached(x1)
        if ym is None:
            ym = f_cached(xm)

        integral = (x1 - x0) / 6.0 * (y0 + 4.0 * ym + y1)
        return integral, y0, y1, ym

    def recurse(x0: float, x1: float, local_delta: float) -> float:
        # I_i^(1)
        i1, y0, y1, ym = simpson_one_interval(x0, x1)

        # I_i^(2)
        xm = (x0 + x1) / 2.0
        xl = (x0 + xm) / 2.0
        xr = (xm + x1) / 2.0

        yl = f_cached(xl)
        yr = f_cached(xr)

        left = (xm - x0) / 6.0 * (y0 + 4.0 * yl + ym)
        right = (x1 - xm) / 6.0 * (ym + 4.0 * yr + y1)
        i2 = left + right

        # Умова збіжності
        if abs(i1 - i2) <= local_delta:
            return i2

        return recurse(x0, xm, local_delta / 2.0) + recurse(xm, x1, local_delta / 2.0)

    integral = recurse(a, b, delta)
    return integral, eval_count


# ------------------------------------------------------------
# 8. Побудова графіків
# ------------------------------------------------------------
def plot_function():
    x = np.linspace(A, B, 1000)
    y = np.array([f(xi) for xi in x])

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label=r'$f(x)=50+20\sin(\pi x/12)+5e^{-0.2(x-12)^2}$')
    plt.title('Графік функції навантаження на сервер')
    plt.xlabel('Час, x (год)')
    plt.ylabel('Навантаження, f(x)')
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_error_vs_n(results, n_opt):
    n_values = [item[0] for item in results]
    errors = [item[2] for item in results]

    plt.figure(figsize=(10, 6))
    plt.plot(n_values, errors, marker='o', markersize=3, label=r'$e(N)=|I(N)-I_0|$')

    if n_opt is not None:
        err_opt = next(item[2] for item in results if item[0] == n_opt)
        plt.scatter([n_opt], [err_opt], s=80, label=f'Nopt = {n_opt}')

    plt.yscale('log')
    plt.title('Залежність похибки від числа розбиттів N')
    plt.xlabel('N')
    plt.ylabel('e(N)')
    plt.grid(True, which='both')
    plt.legend()
    plt.show()


def plot_adaptive_results(delta_values, adaptive_errors, eval_counts):
    plt.figure(figsize=(10, 6))
    plt.plot(delta_values, adaptive_errors, marker='o')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Адаптивний алгоритм: залежність похибки від δ')
    plt.xlabel('δ')
    plt.ylabel('Похибка')
    plt.grid(True, which='both')
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(delta_values, eval_counts, marker='o')
    plt.xscale('log')
    plt.title('Адаптивний алгоритм: залежність числа обчислень f(x) від δ')
    plt.xlabel('δ')
    plt.ylabel('Кількість обчислень f(x)')
    plt.grid(True, which='both')
    plt.show()



def main():
    print("ЛАБОРАТОРНА РОБОТА №5")
    print("=" * 78)

    # 1. Точне значення інтегралу
    i_exact = exact_integral()
    print("\n1. ТОЧНЕ ЗНАЧЕННЯ ІНТЕГРАЛУ")
    print(f"I0 = {i_exact:.15f}")

    # 2. Дослідження e(N)
    results, n_opt, i_opt, eps_opt = find_n_opt(i_exact, EPS_TARGET)

    print("\n2. ДОСЛІДЖЕННЯ ЗАЛЕЖНОСТІ e(N)=|I(N)-I0| ВІД N")
    print(f"{'N':>6} {'I(N)':>22} {'e(N)':>22}")
    print("-" * 56)
    for n, i_n, err in results:
        if n <= 40 or n % 50 == 0:
            print(f"{n:6d} {i_n:22.15f} {err:22.15e}")

    if n_opt is not None:
        print("\n3. ОПТИМАЛЬНЕ ЗНАЧЕННЯ Nopt")
        print(f"Nopt   = {n_opt}")
        print(f"I(Nopt)= {i_opt:.15f}")
        print(f"epsopt = |I(Nopt)-I0| = {eps_opt:.15e}")
    else:
        print("\nУ діапазоні N = 10..1000 точність 1e-12 не досягнута.")

    # 3. Вибір N0
    n0, warning = choose_n0(n_opt)
    print("\n4. ВИБІР N0")
    if warning:
        print("Умову N0 < Nopt/10 та кратність 8 одночасно виконати неможливо.")
        print("Тому взято N0 = 8 як найменше значення, кратне 8.")
    print(f"N0 = {n0}")

    # 4. Похибка при N0
    i_n0 = simpson_composite(n0)
    eps0 = abs(i_n0 - i_exact)

    print("\n5. ПОХИБКА ЧИСЕЛЬНОГО ІНТЕГРУВАННЯ ПРИ N0")
    print(f"I(N0)  = {i_n0:.15f}")
    print(f"eps0   = |I(N0)-I0| = {eps0:.15e}")

    # 5. Метод Рунге-Ромберга
    i_n0_half = simpson_composite(n0 // 2)
    i_r = runge_romberg(i_n0, i_n0_half)
    eps_r = abs(i_r - i_exact)

    print("\n6. МЕТОД РУНГЕ-РОМБЕРГА")
    print(f"I(N0/2) = {i_n0_half:.15f}")
    print(f"IR      = {i_r:.15f}")
    print(f"epsR    = |IR - I0| = {eps_r:.15e}")

    # 6. Метод Ейткена
    i_n0_quarter = simpson_composite(n0 // 4)
    i_e, p = aitken_method(i_n0, i_n0_half, i_n0_quarter)
    eps_e = abs(i_e - i_exact)

    print("\n7. МЕТОД ЕЙТКЕНА")
    print(f"I(N0/4) = {i_n0_quarter:.15f}")
    print(f"IE      = {i_e:.15f}")
    print(f"p       = {p:.15f}")
    print(f"epsE    = |IE - I0| = {eps_e:.15e}")

    # 7. Порівняння похибок
    print("\n8. ПОРІВНЯННЯ ПОХИБОК")
    print(f"{'Метод':<30} {'Похибка':>22}")
    print("-" * 54)
    print(f"{'Сімпсон при N0':<30} {eps0:22.15e}")
    print(f"{'Рунге-Ромберг':<30} {eps_r:22.15e}")
    print(f"{'Ейткен':<30} {eps_e:22.15e}")

    # 8. Адаптивний алгоритм
    print("\n9. АДАПТИВНИЙ АЛГОРИТМ")
    delta_values = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
    adaptive_errors = []
    eval_counts = []

    print(f"{'delta':>12} {'I_adapt':>22} {'похибка':>22} {'обч. f(x)':>12}")
    print("-" * 72)

    for delta in delta_values:
        i_adapt, count = adaptive_simpson(delta)
        err = abs(i_adapt - i_exact)
        adaptive_errors.append(err)
        eval_counts.append(count)

        print(f"{delta:12.1e} {i_adapt:22.15f} {err:22.15e} {count:12d}")

    # 9. Графіки
    plot_function()
    plot_error_vs_n(results, n_opt)
    plot_adaptive_results(delta_values, adaptive_errors, eval_counts)


if __name__ == "__main__":
    main()
