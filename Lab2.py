import numpy as np
import matplotlib.pyplot as plt
import time
import math

# Дискретне перетворення Фур'є
def calculate_dft_member(f, k, N):
    """
    1. Підпрограма для обчислення одного (k-го) члена ДПФ у тригонометричній формі.
    Повертає A_k, B_k, та кількість операцій (додавання, множення).
    """
    Ak, Bk = 0.0, 0.0
    additions, multiplications = 0, 0
    
    for m in range(N):
        angle = 2 * math.pi * k * m / N
        cos_val = math.cos(angle)
        sin_val = math.sin(angle)
        
        # Ak = sum(f_m * cos(...))
        Ak += f[m] * cos_val
        # Bk = sum(-f_m * sin(...))  (стандартне ДПФ має знак мінус)
        Bk -= f[m] * sin_val
        
        multiplications += 4 # k*m, ділення на N, множення на 2*pi, множення на f[m]
        additions += 1     
    return Ak, Bk, additions, multiplications

def compute_dft(f, N):
    """
    2, 4. Головна підпрограма для обчислення коефіцієнта C_k = A_k + jB_k як суми ряду.
    """
    C = np.zeros(N, dtype=complex)
    total_add = 0
    total_mult = 0
    
    start_time = time.perf_counter()
    
    for k in range(N):
        Ak, Bk, add_ops, mult_ops = calculate_dft_member(f, k, N)
        C[k] = complex(Ak, Bk)
        total_add += add_ops
        total_mult += mult_ops
        
    end_time = time.perf_counter()
    exec_time = end_time - start_time  
    return C, exec_time, total_add, total_mult

def plot_spectrum(C, N, title_prefix=""):
    """
    3. Підпрограма для побудови графіків спектру амплітуд та фаз.
    """
    amplitudes = np.abs(C)
    phases = np.angle(C)
    
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.stem(range(N), amplitudes, basefmt="b-")
    plt.title(f'{title_prefix} Спектр амплітуд |C_k|')
    plt.xlabel('k')
    plt.ylabel('Амплітуда')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.stem(range(N), phases, basefmt="b-")
    plt.title(f'{title_prefix} Спектр фаз arg(C_k)')
    plt.xlabel('k')
    plt.ylabel('Фаза (радіани)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# Аналоговий сигнал та ОДПФ
def get_binary_signal(n):
    """
    Формує 8-точковий сигнал s(nT) на основі N = 96 + n у двійковій системі.
    """
    N_val = 96 + n
    # Переводимо у двійкову систему та доповнюємо нулями до 8 біт
    bin_str = format(N_val, '08b')
    # Перетворюємо у список чисел
    bits = [int(b) for b in bin_str]
    
    # Для непарного варіанту у 8-й розряд (індекс 0) вставити 1, парним 0
    if n % 2 != 0:
        bits[0] = 1 # Непарний
    else:
        bits[0] = 0 # Парний    
    return np.array(bits)

def compute_idft(C, N):
    """
    Обчислення оберненого ДПФ (ОДПФ)
    """
    s_restored = np.zeros(N, dtype=complex)
    for n_idx in range(N):
        val = 0
        for k in range(N):
            angle = 2 * math.pi * k * n_idx / N
            val += C[k] * complex(math.cos(angle), math.sin(angle))
        s_restored[n_idx] = val / N
    return s_restored

def main():
    try:
        n = int(input("Введіть ваш номер у журналі (n): "))
    except ValueError:
        print("Будь ласка, введіть ціле число.")
        return

    print("\n--- ЧАСТИНА I: ДПФ довільного сигналу ---")
    N1 = 10 + n
    # Генеруємо довільний вхідний вектор
    f_input = np.random.rand(N1) * 10 
    print(f"Згенеровано вектор з {N1} елементів.")
    
    C1, t_exec, adds, mults = compute_dft(f_input, N1)
    
    print(f"Час обчислення ДПФ: {t_exec:.6f} секунд")
    print(f"Кількість операцій додавання: {adds}")
    print(f"Кількість операцій множення: {mults}")
    
    plot_spectrum(C1, N1, title_prefix="Частина I:")

    print("\n--- ЧАСТИНА II: Відтворення аналогового сигналу ---")
    s_bits = get_binary_signal(n)
    print(f"Згенеровано набір відліків s(nT) (8 біт): {s_bits}")
    
    # Визначаємо комплексні коефіцієнти C_k для цих 8 відліків
    C2, _, _, _ = compute_dft(s_bits, 8)
    
    print("\nКомплексні коефіцієнти C_k (модулі та аргументи):")
    for idx, c_val in enumerate(C2):
        print(f"C_{idx} = {c_val.real:.4f} + j({c_val.imag:.4f}) | Модуль: {abs(c_val):.4f} | Фаза: {np.angle(c_val):.4f} рад")
    
    plot_spectrum(C2, 8, title_prefix="Частина II:")
    
    # Будуємо графік аналогового сигналу
    t = np.linspace(0, 8, 500)
    s_analog = np.zeros_like(t)
    # Зворотне перетворення для неперервного часу (апроксимація)
    for k in range(8):
        # Реальна частина суми гармонік
        s_analog += (C2[k] * np.exp(1j * 2 * np.pi * k * t / 8)).real / 8
        
    plt.figure(figsize=(10, 4))
    plt.plot(t, s_analog, label="Аналоговий сигнал s(t)")
    plt.stem(range(8), s_bits, linefmt='r-', markerfmt='ro', basefmt='k-', label="Дискретні відліки s(nT)")
    plt.title("Відтворення аналогового сигналу")
    plt.xlabel("Час t")
    plt.ylabel("s(t)")
    plt.legend()
    plt.grid()
    plt.show()

    print("\n--- ЧАСТИНА III: Обернене дискретне перетворення Фур'є ---")
    s_restored = compute_idft(C2, 8)
    print("\nВідновлені відліки ОДПФ (мають співпадати з початковими бітами):")
    for idx, val in enumerate(s_restored):
        print(f"s({idx}T) = {val.real:.4f}")
        
    print("\nАналітичні вирази для відліків s(0*T) та s(1*T):")
    print("s(0) = (1/8) * SUM [ C_k * e^(j*2*pi*k*0/8) ] = (1/8) * SUM [ C_k ]")
    print("s(1) = (1/8) * SUM [ C_k * e^(j*2*pi*k*1/8) ]")

if __name__ == "__main__":
    main()