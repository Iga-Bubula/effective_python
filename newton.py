import argparse
import math


def make_function(expr):
    allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("__")}

    def f(x):
        local_vars = {"x": x, **allowed_names}
        return eval(expr, {"__builtins__": {}}, local_vars)

    return f


def newton_method(f, x0, h=1e-5, max_steps=100, tol=1e-7):
    x = x0
    for step in range(1, max_steps + 1):
        fx = f(x)
        if abs(fx) < tol:
            return x, step
        dfx = (f(x + h) - f(x - h)) / (2 * h)
        if dfx == 0:
            raise ZeroDivisionError(f"Pochodna równa 0 w punkcie x = {x}")
        x_next = x - fx / dfx
        if abs(x_next - x) < tol:
            return x_next, step
        x = x_next
    return x, max_steps


def main():
    parser = argparse.ArgumentParser(
        description="Program znajdujący miejsca zerowe funkcji metodą Newtona."
    )
    parser.add_argument(
        "func", type=str, help="Wzór funkcji zmiennej x, np. 'x**2 - 2'"
    )
    parser.add_argument(
        "-x", "--x0", type=float, default=1.0, help="Punkt startowy (domyślnie: 1.0)"
    )
    parser.add_argument(
        "-d",
        "--step-h",
        dest="h",
        type=float,
        default=1e-5,
        help="Wielkość kroku h w pochodnej (domyślnie: 1e-5)",
    )
    parser.add_argument(
        "-n",
        "--steps",
        type=int,
        default=100,
        help="Maksymalna ilość kroków metody (domyślnie: 100)",
    )
    parser.add_argument(
        "-e",
        "--eps",
        type=float,
        default=1e-7,
        help="Dokładność obliczeń (domyślnie: 1e-7)",
    )

    args = parser.parse_args()
    f = make_function(args.func)

    try:
        root, steps = newton_method(
            f, x0=args.x0, h=args.h, max_steps=args.steps, tol=args.eps
        )
        print(f"Znalezione miejsce zerowe: {root} (w {steps} krokach)")
        print(f"Wartość funkcji f(x) = {f(root)}")
    except Exception as e:
        print(f"Błąd obliczeń: {e}")


if __name__ == "__main__":
    main()