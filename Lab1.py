import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate

# Підпрограма для точного обчислення функції
def f(x, n, is_even):
    """Обчислює точне значення функції залежно від варіанту (парний/непарний)"""
    if is_even:
        return (x**n) * np.exp(-(x**2) / n)  # Для парних номерів на [-pi, pi]
    else:
        return n * np.sin(np.pi * n * x)     # Для непарних номерів на [0, pi]

# Підпрограми для обчислення коефіцієнтів Фур'є ak та bk
def calc_fourier_coeffs(n, is_even, N):
    # Визначаємо межі інтегрування згідно з варіантом
    if is_even:
        a, b = -np.pi, np.pi
    else:
        a, b = 0, np.pi
        
    T = b - a             # Період
    w0 = 2 * np.pi / T    # Кутова частота
    
    a_coeffs = []
    b_coeffs = []
    
    # Обчислюємо a0 (k=0)
    a0, _ = integrate.quad(lambda x: f(x, n, is_even), a, b)
    a_coeffs.append(a0 * 2 / T)
    b_coeffs.append(0)    # b0 за визначенням 0
    
    # Обчислюємо ak та bk для k від 1 до N
    for k in range(1, N + 1):
        ak, _ = integrate.quad(lambda x: f(x, n, is_even) * np.cos(k * w0 * x), a, b)
        bk, _ = integrate.quad(lambda x: f(x, n, is_even) * np.sin(k * w0 * x), a, b)
        a_coeffs.append(ak * 2 / T)
        b_coeffs.append(bk * 2 / T)
        
    return a_coeffs, b_coeffs, w0, a, b

# Підпрограма для наближення рядом Фур'є з точністю до порядку N
def fourier_approx(x, a_coeffs, b_coeffs, w0, N):
    result = a_coeffs[0] / 2
    for k in range(1, N + 1):
        result += a_coeffs[k] * np.cos(k * w0 * x) + b_coeffs[k] * np.sin(k * w0 * x)
    return result

# Підпрограма для побудови графіків в часовій та частотній областях
def plot_results(x_vals, y_true, y_approx, a_coeffs, b_coeffs, N):
    plt.figure(figsize=(14, 6))
    
    # Графік функції та наближення
    plt.subplot(1, 2, 1)
    plt.plot(x_vals, y_true, label='Точна функція f(x)', linewidth=2)
    plt.plot(x_vals, y_approx, label=f'Наближення Фур\'є (N={N})', linestyle='--', color='orange')
    plt.title('Наближення функції')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    
    # Графік коефіцієнтів (спектр гармонік)
    plt.subplot(1, 2, 2)
    k_vals = np.arange(N + 1)
    plt.stem(k_vals - 0.1, a_coeffs, linefmt='b-', markerfmt='bo', basefmt='k-', label='ak (косинуси)')
    plt.stem(k_vals + 0.1, b_coeffs, linefmt='r-', markerfmt='ro', basefmt='k-', label='bk (синуси)')
    plt.title('Коефіцієнти Фур\'є в частотній області')
    plt.xlabel('Номер гармоніки (k)')
    plt.ylabel('Амплітуда коефіцієнта')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# Підпрограма для оцінки відносної похибки
def calc_error(y_true, y_approx):
    # Додаємо невелике число epsilon, щоб уникнути ділення на нуль, якщо y_true = 0
    epsilon = 1e-10
    abs_err = np.abs(y_true - y_approx)
    rel_err = abs_err / (np.abs(y_true) + epsilon)
    mean_rel_err = np.mean(rel_err) * 100 # у відсотках
    return mean_rel_err

# Підпрограма для зберігання результатів у файл
def save_results(filename, N, a_coeffs, b_coeffs, error):
    with open(filename, 'w', encoding='utf-8') as file:
        file.write(f"--- Результати Лабораторної роботи №1 ---\n")
        file.write(f"Порядок наближення N: {N}\n\n")
        file.write("Коефіцієнти тригонометричного ряду Фур'є:\n")
        file.write(f"a0 = {a_coeffs[0]:.6f}\n")
        for k in range(1, N + 1):
            file.write(f"Гармоніка k={k}: a{k} = {a_coeffs[k]:.6f}, b{k} = {b_coeffs[k]:.6f}\n")
        file.write(f"\nСередня відносна похибка наближення: {error:.4f}%\n")

# Головна програма
def main():
    try:
        n = int(input("Введіть ваш номер у журналі (n): "))
        N = int(input("Введіть порядок ряду Фур'є (N, наприклад 10): "))
    except ValueError:
        print("Помилка: потрібно вводити цілі числа.")
        return

    is_even = (n % 2 == 0)
    
    print("Триває обчислення коефіцієнтів... Зачекайте.")
    a_coeffs, b_coeffs, w0, a, b = calc_fourier_coeffs(n, is_even, N)
    
    # Генеруємо 500 точок для плавної побудови графіків та обчислення похибки
    x_vals = np.linspace(a, b, 500)
    y_true = np.array([f(x, n, is_even) for x in x_vals])
    y_approx = np.array([fourier_approx(x, a_coeffs, b_coeffs, w0, N) for x in x_vals])
    
    # Рахуємо похибку
    error = calc_error(y_true, y_approx)
    print(f"Середня відносна похибка: {error:.4f}%")
    
    # Зберігаємо у файл
    filename = "lab1_results.txt"
    save_results(filename, N, a_coeffs, b_coeffs, error)
    print(f"Дані успішно збережено у файл '{filename}'.")
    
    # Виводимо графіки
    plot_results(x_vals, y_true, y_approx, a_coeffs, b_coeffs, N)

if __name__ == "__main__":
    main()