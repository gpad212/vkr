import math
import os
import random
import shutil
from dataclasses import dataclass

import cv2
import jpegio as jio
import numpy as np


# ============================================================
# НАСТРОЙКИ ОДНОГО ЭКСПЕРИМЕНТА
# ============================================================

# На вход подается JPEG-файл в оттенках серого.
COVER_IMAGE = "gray_q75_lena.jpg"

PAYLOAD_BITS = 9000
KEY = 12345

NPOP = 30
EPOCH = 50

STEGO_IMAGE = "stego_ga_shield2_gray_q75_lena.jpg"
TEMP_DIR = "_tmp_ga_shield2_final"


@dataclass
class EmbedItem:
    y: int
    x: int
    original: int
    l: int
    m: int
    s1: int
    s2: int
    needs_change: bool


def int_to_bits(value, width):
    return format(value, f"0{width}b")


def psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)

    if mse == 0:
        return float("inf")

    return 20 * math.log10(255.0 / math.sqrt(mse))


def shield2_capacity(c):
    a = abs(int(c))

    if 2 <= a <= 31:
        return 1

    if 32 <= a <= 63:
        return 2

    if a >= 64:
        return 3

    return 0


def lsb_value(c, l):
    return int(c) % (1 << l)


def formula1(c, m, l):
    return int(c + m - lsb_value(c, l))


def formula2(c, m, l):
    return int(c - ((1 << l) - (m - lsb_value(c, l))))


def class_bounds(c):
    a = abs(int(c))

    if 2 <= a <= 31:
        return 2, 31

    if 32 <= a <= 63:
        return 32, 63

    return 64, 4096


def same_sign(a, b):
    return (a >= 0 and b >= 0) or (a < 0 and b < 0)


def valid_candidate(original, candidate, m, l):
    low, high = class_bounds(original)

    return (
        same_sign(original, candidate)
        and low <= abs(int(candidate)) <= high
        and lsb_value(candidate, l) == m
    )


def readjust_value(original, candidate, m, l):
    if valid_candidate(original, candidate, m, l):
        return int(candidate)

    step = 1 << l

    for k in range(1, 300):
        v1 = candidate + k * step
        v2 = candidate - k * step

        if valid_candidate(original, v1, m, l):
            return int(v1)

        if valid_candidate(original, v2, m, l):
            return int(v2)

    low, high = class_bounds(original)
    sign = -1 if original < 0 else 1

    best = original
    best_dist = 10 ** 9

    for mag in range(low, high + 1):
        v = sign * mag

        if lsb_value(v, l) == m:
            dist = abs(v - original)

            if dist < best_dist:
                best = v
                best_dist = dist

    return int(best)


def build_payload_bits(payload_len, key):
    rnd = random.Random(key + payload_len)

    payload = ""
    for _ in range(payload_len):
        payload += str(rnd.randint(0, 1))

    header = int_to_bits(payload_len, 32)

    return header + payload, payload


def collect_eligible_positions(coeffs):
    positions = []
    capacity = 0

    h, w = coeffs.shape

    for y in range(h):
        for x in range(w):
            # DC-коэффициент каждого блока 8x8 не используем.
            if y % 8 == 0 and x % 8 == 0:
                continue

            c = int(coeffs[y, x])
            l = shield2_capacity(c)

            if l > 0:
                positions.append((y, x))
                capacity += l

    return positions, capacity


def prepare_embedding_problem(coeffs):
    all_bits, payload_bits = build_payload_bits(PAYLOAD_BITS, KEY)

    positions, capacity = collect_eligible_positions(coeffs)

    if capacity < len(all_bits):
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

        if lsb_value(c, l) == m:
            item = EmbedItem(
                y=y, x=x, original=c, l=l, m=m,
                s1=c, s2=c, needs_change=False
            )
        else:
            s1 = readjust_value(c, formula1(c, m, l), m, l)
            s2 = readjust_value(c, formula2(c, m, l), m, l)

            item = EmbedItem(
                y=y, x=x, original=c, l=l, m=m,
                s1=s1, s2=s2, needs_change=True
            )

        items.append(item)
        bit_index += l

    return items, payload_bits, capacity, bit_index


def build_stego_coeffs(base_coeffs, items, chromosome):
    stego_coeffs = base_coeffs.copy()
    gene_index = 0

    for item in items:
        if not item.needs_change:
            continue

        if chromosome[gene_index] == 0:
            stego_coeffs[item.y, item.x] = item.s1
        else:
            stego_coeffs[item.y, item.x] = item.s2

        gene_index += 1

    return stego_coeffs


def write_jpeg_with_coeffs(base_jpeg_path, coeffs, out_path):
    jpeg = jio.read(base_jpeg_path)
    jpeg.coef_arrays[0][:] = coeffs
    jio.write(jpeg, out_path)


def fitness(base_jpeg_path, cover_img, base_coeffs, items, chromosome, temp_path):
    stego_coeffs = build_stego_coeffs(base_coeffs, items, chromosome)
    write_jpeg_with_coeffs(base_jpeg_path, stego_coeffs, temp_path)

    stego_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)

    return psnr(cover_img, stego_img)


def evaluate_population(population, base_jpeg_path, cover_img, base_coeffs, items, prefix):
    fitnesses = []

    for i, chromosome in enumerate(population):
        temp_path = os.path.join(TEMP_DIR, f"{prefix}_{i}.jpg")
        value = fitness(base_jpeg_path, cover_img, base_coeffs, items, chromosome, temp_path)
        fitnesses.append(value)

    return fitnesses


def random_chromosome(length, rnd):
    return [rnd.randint(0, 1) for _ in range(length)]


def sigmoid(x):
    x = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def extract_payload(stego_jpeg_path):
    jpeg = jio.read(stego_jpeg_path)
    coeffs = jpeg.coef_arrays[0].copy().astype(np.int32)

    positions, _ = collect_eligible_positions(coeffs)

    rnd = random.Random(KEY)
    rnd.shuffle(positions)

    extracted_bits = ""

    for y, x in positions:
        c = int(coeffs[y, x])
        l = shield2_capacity(c)

        if l <= 0:
            continue

        value = lsb_value(c, l)
        extracted_bits += int_to_bits(value, l)

        if len(extracted_bits) >= 32:
            payload_len = int(extracted_bits[:32], 2)

            if len(extracted_bits) >= 32 + payload_len:
                return extracted_bits[32:32 + payload_len]

    return ""


def count_bit_errors(a, b):
    n = min(len(a), len(b))

    errors = 0

    for i in range(n):
        if a[i] != b[i]:
            errors += 1

    errors += abs(len(a) - len(b))

    return errors


PC = 0.7
PM = 0.2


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


def crossover(parent1, parent2, rnd):
    n = len(parent1)

    if n < 2:
        return parent1[:], parent2[:]

    mode = rnd.choice(["one", "two", "uniform"])

    if mode == "one":
        p = rnd.randint(1, n - 1)

        child1 = parent1[:p] + parent2[p:]
        child2 = parent2[:p] + parent1[p:]

        return child1, child2

    if mode == "two" and n >= 3:
        p1 = rnd.randint(1, n - 2)
        p2 = rnd.randint(p1 + 1, n - 1)

        child1 = parent1[:p1] + parent2[p1:p2] + parent1[p2:]
        child2 = parent2[:p1] + parent1[p1:p2] + parent2[p2:]

        return child1, child2

    child1 = []
    child2 = []

    for i in range(n):
        if rnd.random() < 0.5:
            child1.append(parent1[i])
            child2.append(parent2[i])
        else:
            child1.append(parent2[i])
            child2.append(parent1[i])

    return child1, child2


def mutate(chromosome, rnd):
    result = chromosome[:]

    if len(result) > 0:
        i = rnd.randrange(len(result))
        result[i] ^= 1

    return result


def run_optimizer(base_jpeg_path, cover_img, base_coeffs, items):
    chromosome_length = sum(1 for item in items if item.needs_change)

    rnd = random.Random(KEY)
    population = []

    for _ in range(NPOP):
        population.append(random_chromosome(chromosome_length, rnd))

    for epoch in range(EPOCH):
        fitnesses = evaluate_population(
            population, base_jpeg_path, cover_img, base_coeffs, items, f"ga_{epoch}"
        )

        children = []
        crossover_count = int((PC * NPOP) / 2)

        for _ in range(crossover_count):
            parent1 = roulette_select(population, fitnesses, rnd)
            parent2 = roulette_select(population, fitnesses, rnd)

            child1, child2 = crossover(parent1, parent2, rnd)

            children.append(child1)
            children.append(child2)

        mutants = []
        mutation_count = int(PM * NPOP)

        for _ in range(mutation_count):
            parent = roulette_select(population, fitnesses, rnd)
            mutants.append(mutate(parent, rnd))

        all_population = population + children + mutants
        all_fitnesses = evaluate_population(
            all_population, base_jpeg_path, cover_img, base_coeffs, items, f"ga_all_{epoch}"
        )

        ranked = sorted(
            zip(all_population, all_fitnesses),
            key=lambda x: x[1],
            reverse=True
        )

        population = [ranked[i][0][:] for i in range(NPOP)]

    final_fitnesses = evaluate_population(
        population, base_jpeg_path, cover_img, base_coeffs, items, "ga_final"
    )

    best_index = max(range(len(population)), key=lambda i: final_fitnesses[i])

    return population[best_index]


def main():
    os.makedirs(TEMP_DIR, exist_ok=True)

    jpeg = jio.read(COVER_IMAGE)
    coeffs = jpeg.coef_arrays[0].copy().astype(np.int32)

    cover_img = cv2.imread(COVER_IMAGE, cv2.IMREAD_GRAYSCALE)

    items, payload_bits, capacity_bits, embedded_bits = prepare_embedding_problem(coeffs)

    best_chromosome = run_optimizer(
        base_jpeg_path=COVER_IMAGE,
        cover_img=cover_img,
        base_coeffs=coeffs,
        items=items
    )

    stego_coeffs = build_stego_coeffs(coeffs, items, best_chromosome)
    write_jpeg_with_coeffs(COVER_IMAGE, stego_coeffs, STEGO_IMAGE)

    stego_img = cv2.imread(STEGO_IMAGE, cv2.IMREAD_GRAYSCALE)

    final_psnr = psnr(cover_img, stego_img)

    extracted_payload = extract_payload(STEGO_IMAGE)
    bit_errors = count_bit_errors(payload_bits, extracted_payload)

    print("===== RESULT =====")
    print("Method            :", "GA")
    print("Cover image       :", COVER_IMAGE)
    print("Stego image       :", STEGO_IMAGE)
    print("Payload bits      :", PAYLOAD_BITS)
    print("Embedded bits     :", embedded_bits)
    print("Capacity bits     :", capacity_bits)
    print("Chromosome length :", len(best_chromosome))
    print("PSNR              :", f"{final_psnr:.6f}")
    print("Bit errors        :", bit_errors)
    print("Recovered correct :", bit_errors == 0)

    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
