import math
import os
import random

import cv2
import jpegio as jio
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# НАСТРОЙКИ
# ============================================================

COVER_IMAGE = "gray_q75_lena.jpg"
PAYLOAD_BITS = 9000
KEY = 12345

POP_SIZE = 30

GA_PC = 0.7
GA_PM = 0.2



# ============================================================
# ПОДГОТОВКА JPEG И ВСТРАИВАНИЯ
# ============================================================

def psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(255.0 / math.sqrt(mse))


def sigmoid(x):
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def shield2_capacity(c):
    c = abs(int(c))
    if 2 <= c <= 31:
        return 1
    if 32 <= c <= 63:
        return 2
    if c >= 64:
        return 3
    return 0


def readjust_value(original, candidate, m, l):
    step = 1 << l
    original = int(original)

    if 2 <= abs(original) <= 31:
        low, high = 2, 31
    elif 32 <= abs(original) <= 63:
        low, high = 32, 63
    else:
        low, high = 64, 4096

    def is_ok(v):
        return (
            ((original >= 0 and v >= 0) or (original < 0 and v < 0))
            and low <= abs(int(v)) <= high
            and int(v) % step == m
        )

    if is_ok(candidate):
        return int(candidate)

    for k in range(1, 300):
        if is_ok(candidate + k * step):
            return int(candidate + k * step)
        if is_ok(candidate - k * step):
            return int(candidate - k * step)

    sign = -1 if original < 0 else 1
    best = original
    best_dist = 10 ** 9

    for mag in range(low, high + 1):
        v = sign * mag
        if v % step == m and abs(v - original) < best_dist:
            best = v
            best_dist = abs(v - original)

    return int(best)


def prepare_embedding_problem(coeffs):
    rnd = random.Random(KEY + PAYLOAD_BITS)

    payload_bits = ""
    for _ in range(PAYLOAD_BITS):
        payload_bits += str(rnd.randint(0, 1))

    all_bits = format(PAYLOAD_BITS, "032b") + payload_bits

    positions = []
    capacity_bits = 0

    h, w = coeffs.shape

    for y in range(h):
        for x in range(w):
            if y % 8 == 0 and x % 8 == 0:
                continue

            c = int(coeffs[y, x])
            l = shield2_capacity(c)

            if l > 0:
                positions.append((y, x))
                capacity_bits += l

    if capacity_bits < len(all_bits):
        raise ValueError("Недостаточная вместимость изображения")

    rnd = random.Random(KEY)
    rnd.shuffle(positions)

    items = []
    bit_index = 0

    for y, x in positions:
        if bit_index >= len(all_bits):
            break

        c = int(coeffs[y, x])
        l = shield2_capacity(c)

        bits = all_bits[bit_index:bit_index + l]
        if len(bits) < l:
            bits += "0" * (l - len(bits))

        m = int(bits, 2)
        mod = c % (1 << l)

        if mod == m:
            items.append((y, x, c, l, m, c, c, False))
        else:
            s1 = c + m - mod
            s2 = c - ((1 << l) - (m - mod))

            s1 = readjust_value(c, s1, m, l)
            s2 = readjust_value(c, s2, m, l)

            items.append((y, x, c, l, m, s1, s2, True))

        bit_index += l

    return items, payload_bits, capacity_bits, bit_index


def build_stego_coeffs(coeffs, items, chromosome):
    stego_coeffs = coeffs.copy()
    gene_index = 0

    for item in items:
        y, x, c, l, m, s1, s2, needs_change = item

        if not needs_change:
            continue

        if chromosome[gene_index] == 0:
            stego_coeffs[y, x] = s1
        else:
            stego_coeffs[y, x] = s2

        gene_index += 1

    return stego_coeffs


def write_jpeg_with_coeffs(base_jpeg_path, coeffs, out_path):
    jpeg = jio.read(base_jpeg_path)
    jpeg.coef_arrays[0][:] = coeffs
    jio.write(jpeg, out_path)


def get_fitness(base_jpeg_path, cover_img, coeffs, items, chromosome, temp_path):
    stego_coeffs = build_stego_coeffs(coeffs, items, chromosome)
    write_jpeg_with_coeffs(base_jpeg_path, stego_coeffs, temp_path)

    stego_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
    value = psnr(cover_img, stego_img)

    if os.path.exists(temp_path):
        os.remove(temp_path)

    return value


def evaluate_population(population, base_jpeg_path, cover_img, coeffs, items):
    fitnesses = []

    for i in range(len(population)):
        temp_path = os.path.join(TEMP_DIR, f"fit_{i}.jpg")
        value = get_fitness(base_jpeg_path, cover_img, coeffs, items, population[i], temp_path)
        fitnesses.append(value)

    return fitnesses


def sort_population(population, fitnesses):
    ranked = sorted(zip(population, fitnesses), key=lambda x: x[1], reverse=True)
    population = [x[0][:] for x in ranked]
    fitnesses = [x[1] for x in ranked]
    return population, fitnesses


def extract_payload(stego_jpeg_path):
    jpeg = jio.read(stego_jpeg_path)
    coeffs = jpeg.coef_arrays[0].copy().astype(np.int32)

    positions = []
    h, w = coeffs.shape

    for y in range(h):
        for x in range(w):
            if y % 8 == 0 and x % 8 == 0:
                continue

            if shield2_capacity(coeffs[y, x]) > 0:
                positions.append((y, x))

    rnd = random.Random(KEY)
    rnd.shuffle(positions)

    extracted_bits = ""

    for y, x in positions:
        c = int(coeffs[y, x])
        l = shield2_capacity(c)

        if l <= 0:
            continue

        value = c % (1 << l)
        extracted_bits += format(value, f"0{l}b")

        if len(extracted_bits) >= 32:
            payload_len = int(extracted_bits[:32], 2)

            if len(extracted_bits) >= 32 + payload_len:
                return extracted_bits[32:32 + payload_len]

    return ""


def count_bit_errors(a, b):
    errors = 0
    n = min(len(a), len(b))

    for i in range(n):
        if a[i] != b[i]:
            errors += 1

    errors += abs(len(a) - len(b))
    return errors


# ============================================================
# ГЕНЕТИЧЕСКИЙ АЛГОРИТМ
# ============================================================

def roulette_select(population, fitnesses, rnd):
    min_fit = min(fitnesses)
    shift = -min_fit + 1e-9 if min_fit <= 0 else 0.0
    weights = [f + shift for f in fitnesses]
    total = sum(weights)

    if total <= 0:
        return population[rnd.randrange(len(population))][:]

    r = rnd.random() * total
    s = 0.0

    for chromosome, weight in zip(population, weights):
        s += weight
        if s >= r:
            return chromosome[:]

    return population[-1][:]


def ga_stage(population, base_jpeg_path, cover_img, coeffs, items, iterations, seed):
    rnd = random.Random(seed)

    fitnesses = evaluate_population(population, base_jpeg_path, cover_img, coeffs, items)
    history = []

    for _ in range(iterations):
        children = []

        for _ in range(int((GA_PC * POP_SIZE) / 2)):
            parent1 = roulette_select(population, fitnesses, rnd)
            parent2 = roulette_select(population, fitnesses, rnd)

            if len(parent1) < 2:
                child1 = parent1[:]
                child2 = parent2[:]
            else:
                p = rnd.randint(1, len(parent1) - 1)
                child1 = parent1[:p] + parent2[p:]
                child2 = parent2[:p] + parent1[p:]

            children.append(child1)
            children.append(child2)

        mutants = []

        for _ in range(int(GA_PM * POP_SIZE)):
            parent = roulette_select(population, fitnesses, rnd)

            if len(parent) > 0:
                i = rnd.randrange(len(parent))
                parent[i] ^= 1

            mutants.append(parent)

        all_population = population + children + mutants
        all_fitnesses = evaluate_population(all_population, base_jpeg_path, cover_img, coeffs, items)

        population, fitnesses = sort_population(all_population, all_fitnesses)
        population = population[:POP_SIZE]
        fitnesses = fitnesses[:POP_SIZE]

        history.append(fitnesses[0])

    return population, fitnesses, history


# ============================================================
# БИНАРНЫЙ АЛГОРИТМ ЛЕТУЧИХ МЫШЕЙ
# ============================================================

def bba_stage(population, base_jpeg_path, cover_img, coeffs, items, iterations, seed):
    rnd = random.Random(seed)

    fitnesses = evaluate_population(population, base_jpeg_path, cover_img, coeffs, items)
    population, fitnesses = sort_population(population, fitnesses)

    chromosome_length = len(population[0])
    velocities = [[0.0 for _ in range(chromosome_length)] for _ in range(POP_SIZE)]
    loudness = [1.0 for _ in range(POP_SIZE)]
    pulse = [0.0 for _ in range(POP_SIZE)]

    best_solution = population[0][:]
    best_fitness = fitnesses[0]

    history = []

    f_min = 0.0
    f_max = 2.0
    alpha = 0.9
    gamma = 0.9

    for t in range(1, iterations + 1):
        for i in range(POP_SIZE):
            frequency = f_min + (f_max - f_min) * rnd.random()
            new_solution = []

            for j in range(chromosome_length):
                velocities[i][j] += (population[i][j] - best_solution[j]) * frequency
                probability = sigmoid(velocities[i][j])

                if rnd.random() < probability:
                    new_solution.append(1)
                else:
                    new_solution.append(0)

            if rnd.random() > pulse[i]:
                new_solution = best_solution[:]

                if chromosome_length > 0:
                    flips = max(1, chromosome_length // 30)
                    indexes = rnd.sample(range(chromosome_length), min(flips, chromosome_length))

                    for index in indexes:
                        new_solution[index] ^= 1

            temp_path = os.path.join(TEMP_DIR, f"bba_{t}_{i}.jpg")
            new_fitness = get_fitness(base_jpeg_path, cover_img, coeffs, items, new_solution, temp_path)

            if new_fitness > fitnesses[i] and rnd.random() < loudness[i]:
                population[i] = new_solution
                fitnesses[i] = new_fitness
                loudness[i] *= alpha
                pulse[i] = 1.0 - math.exp(-gamma * t)

            if fitnesses[i] > best_fitness:
                best_fitness = fitnesses[i]
                best_solution = population[i][:]

        population, fitnesses = sort_population(population, fitnesses)
        history.append(best_fitness)

    return population, fitnesses, history

TEST_NAME = "GA+BBA random mix 50/50"
STEGO_IMAGE = "stego_gabba_random_mix_50_50.jpg"
PLOT_IMAGE = "plot_gabba_random_mix_50_50.png"
PLOT_TITLE = "GA+BBA random mix 50/50"
TEMP_DIR = "_tmp_gabba_random_mix_50_50"


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(TEMP_DIR, exist_ok=True)

    jpeg = jio.read(COVER_IMAGE)
    coeffs = jpeg.coef_arrays[0].copy().astype(np.int32)
    cover_img = cv2.imread(COVER_IMAGE, cv2.IMREAD_GRAYSCALE)

    items, payload_bits, capacity_bits, embedded_bits = prepare_embedding_problem(coeffs)
    chromosome_length = sum(1 for item in items if item[7])

    rnd = random.Random(KEY)
    population = []

    for _ in range(POP_SIZE):
        population.append([rnd.randint(0, 1) for _ in range(chromosome_length)])



    population, fitnesses, history1 = ga_stage(population, COVER_IMAGE, cover_img, coeffs, items, 25, KEY + 100)
    population, fitnesses = sort_population(population, fitnesses)

    rnd = random.Random(KEY + 300)
    best_count = int(POP_SIZE * 0.5)
    new_population = []

    for i in range(best_count):
        new_population.append(population[i][:])

    remaining = population[best_count:]
    while len(new_population) < POP_SIZE:
        if len(remaining) > 0:
            new_population.append(rnd.choice(remaining)[:])
        else:
            new_population.append(population[rnd.randrange(len(population))][:])

    population = new_population

    population, fitnesses, history2 = bba_stage(population, COVER_IMAGE, cover_img, coeffs, items, 25, KEY + 200)

    history = history1 + history2


    population, fitnesses = sort_population(population, fitnesses)

    best_chromosome = population[0]
    best_psnr = fitnesses[0]

    stego_coeffs = build_stego_coeffs(coeffs, items, best_chromosome)
    write_jpeg_with_coeffs(COVER_IMAGE, stego_coeffs, STEGO_IMAGE)

    extracted_payload = extract_payload(STEGO_IMAGE)
    bit_errors = count_bit_errors(payload_bits, extracted_payload)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(history) + 1), history, marker="o", markersize=4)
    plt.title(PLOT_TITLE)
    plt.xlabel("Итерация оптимизации")
    plt.ylabel("Лучшее значение PSNR, дБ")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOT_IMAGE, dpi=150)
    plt.close()

    print("===== EXTRA TEST RESULT =====")
    print("Variant           :", TEST_NAME)
    print("Cover image       :", COVER_IMAGE)
    print("Stego image       :", STEGO_IMAGE)
    print("Plot image        :", PLOT_IMAGE)
    print("Payload bits      :", PAYLOAD_BITS)
    print("Embedded bits     :", embedded_bits)
    print("Capacity bits     :", capacity_bits)
    print("Chromosome length :", chromosome_length)
    print("PSNR              :", f"{best_psnr:.6f}")
    print("Bit errors        :", bit_errors)
    print("Recovered correct :", bit_errors == 0)

    for name in os.listdir(TEMP_DIR):
        os.remove(os.path.join(TEMP_DIR, name))

    os.rmdir(TEMP_DIR)


if __name__ == "__main__":
    main()
