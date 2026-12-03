import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate

def f(t, n):
    """
    Обчислює значення функції f(t) згідно з варіантом (n - номер у журналі).
    Враховано коректне піднесення до дробового степеня для від'ємних t.
    """
    if 1 <= n <= 10:
        return t**(2 * n)
    elif n in [11, 12, 14, 15, 17, 18, 20, 21, 23, 24]:
        power = (2 * n + 1) / 3.0
        return np.sign(t) * (np.abs(t)**power)
    elif n in [13, 16, 19, 22]:
        power = (2 * n + 1) / 7.0
        return np.sign(t) * (np.abs(t)**power)
    else:
        return t**(2 * n) # За замовчуванням як для a)

# Підпрограма обчислення k-го члена інтегралу Фур'є 
def compute_fourier_integral_term(n, k, T):
    """
    Обчислює дійсну (Re) та уявну (Im) частини інтегралу Фур'є.
    """
    N = 100 * n
    wk = 2 * np.pi * k / T
    
    # Дійсна частина: інтеграл f(t) * cos(-wk*t)
    def re_integrand(t):
        return f(t, n) * np.cos(-wk * t)
    
    # Уявна частина: інтеграл f(t) * sin(-wk*t)
    def im_integrand(t):
        return f(t, n) * np.sin(-wk * t)
    
    # Інтегруємо на проміжку [-N, N]
    re_F, _ = integrate.quad(re_integrand, -N, N, limit=100)
    im_F, _ = integrate.quad(im_integrand, -N, N, limit=100)
    
    return re_F, im_F

# Підпрограма обчислення спектру амплітуд 
def amplitude_spectrum(re_F, im_F):
    """
    Обчислює амплітуду |F(w_k)| з дійсної та уявної частин.
    """
    return np.sqrt(re_F**2 + im_F**2)

def main():
    try:
        n = int(input("Введіть ваш номер у журналі (n): "))
    except ValueError:
        print("Будь ласка, введіть ціле число.")
        return

    periods_T = [4, 8, 16, 32, 64, 128]
    k_max = 10 # Кількість гармонік для побудови (k = 0, 1, ..., k_max-1)
    
    print(f"Обчислення ІПФ для n={n}, межі інтегрування [-{100*n}, {100*n}]...")
    print("Це може зайняти деякий час через складність інтегрування...")

    # Створюємо фігуру для графіків
    fig, axes = plt.subplots(len(periods_T), 2, figsize=(14, 4 * len(periods_T)))
    fig.suptitle(f"Інтегральне перетворення Фур'є (n={n})", fontsize=16)

    for idx, T in enumerate(periods_T):
        re_vals = []
        amp_vals = []
        k_vals = list(range(k_max))
        
        for k in k_vals:
            re_F, im_F = compute_fourier_integral_term(n, k, T)
            amp_F = amplitude_spectrum(re_F, im_F)
            
            re_vals.append(re_F)
            amp_vals.append(amp_F)
        
        # Графік дійсної частини Re F(w_k)
        axes[idx, 0].plot(k_vals, re_vals, 'bo-', label=f"Re F(w_k), T={T}")
        axes[idx, 0].set_title(f"Дійсна частина Re F(w_k) для T={T}")
        axes[idx, 0].set_xlabel("k")
        axes[idx, 0].set_ylabel("Re F")
        axes[idx, 0].grid(True)
        
        # Графік спектру амплітуд |F(w_k)|
        axes[idx, 1].plot(k_vals, amp_vals, 'ro-', label=f"|F(w_k)|, T={T}")
        axes[idx, 1].set_title(f"Спектр амплітуд |F(w_k)| для T={T}")
        axes[idx, 1].set_xlabel("k")
        axes[idx, 1].set_ylabel("Амплітуда |F|")
        axes[idx, 1].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.97], h_pad=3.0)
    plt.savefig("lab4_graphs.png", bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()