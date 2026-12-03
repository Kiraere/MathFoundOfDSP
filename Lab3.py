import numpy as np
import time
import math

# Алгоритм звичайного ДПФ 
def compute_dft(f):
    N = len(f)
    C = np.zeros(N, dtype=complex)
    additions = 0
    multiplications = 0
    
    start_time = time.perf_counter()
    for k in range(N):
        for m in range(N):
            angle = -2j * math.pi * k * m / N
            factor = np.exp(angle)
            C[k] += f[m] * factor
            # Теоретична кількість операцій для ДПФ: N^2 комплексних множень та N(N-1) додавань
            multiplications += 1
            additions += 1
    end_time = time.perf_counter()
    
    exec_time = end_time - start_time
    return C, exec_time, additions, multiplications

# Алгоритм ШПФ (Швидке перетворення Фур'є)
def compute_fft(x):
    """
    Рекурсивний алгоритм ШПФ (Кулі-Тьюкі) за основою 2.
    Повертає перетворений масив, а також кількість додавань і множень.
    """
    N = len(x)
    if N <= 1:
        return x, 0, 0
    
    # Розділяємо на парні та непарні індекси
    even, add_e, mult_e = compute_fft(x[0::2])
    odd, add_o, mult_o = compute_fft(x[1::2])
    
    T = np.zeros(N // 2, dtype=complex)
    adds = add_e + add_o
    mults = mult_e + mult_o
    
    for k in range(N // 2):
        factor = np.exp(-2j * math.pi * k / N) * odd[k]
        T[k] = factor
        mults += 1  # одне комплексне множення
    
    result = np.zeros(N, dtype=complex)
    for k in range(N // 2):
        result[k] = even[k] + T[k]
        result[k + N // 2] = even[k] - T[k]
        adds += 2   # два комплексних додавання/віднімання
        
    return result, adds, mults

def run_fft_with_timing(f):
    start_time = time.perf_counter()
    C, adds, mults = compute_fft(f)
    end_time = time.perf_counter()
    return C, end_time - start_time, adds, mults

def main():
    try:
        n = int(input("Введіть ваш номер у журналі (n): "))
    except ValueError:
        print("Будь ласка, введіть ціле число.")
        return

    N_base = 10 + n
    
    # Для ШПФ доповнюємо N до найближчого ступеня двійки (наприклад, якщо N=15, стане 16)
    N_pow2 = 1 << (N_base - 1).bit_length() 
    
    print(f"\nГенерація масиву. Базове N = {N_base}, доповнено до ступеня двійки N = {N_pow2} для ШПФ.")
    f_input = np.random.rand(N_pow2)
    
    # Виконання ДПФ
    print("\n--- Виконання класичного ДПФ ---")
    C_dft, time_dft, add_dft, mult_dft = compute_dft(f_input)
    print(f"Час виконання ДПФ: {time_dft:.6f} сек")
    print(f"Кількість операцій: {add_dft} додавань, {mult_dft} множень")
    
    # Виконання ШПФ
    print("\n--- Виконання Швидкого перетворення Фур'є (ШПФ) ---")
    C_fft, time_fft, add_fft, mult_fft = run_fft_with_timing(f_input)
    print(f"Час виконання ШПФ: {time_fft:.6f} сек")
    print(f"Кількість операцій: {add_fft} додавань, {mult_fft} множень")
    
    # Порівняння
    print("\n--- Порівняння алгоритмів ---")
    print(f"ШПФ швидше за ДПФ у {time_dft / time_fft:.2f} разів (на малих масивах різниця може бути незначною через накладні витрати рекурсії в Python).")
    print(f"ШПФ потребує у {mult_dft / mult_fft:.2f} разів менше множень.")
    
    # Перевірка правильності (похибка між двома методами)
    diff = np.max(np.abs(C_dft - C_fft))
    print(f"Максимальна різниця між результатами ДПФ та ШПФ: {diff:.2e} (має бути близькою до нуля)")

if __name__ == "__main__":
    main()