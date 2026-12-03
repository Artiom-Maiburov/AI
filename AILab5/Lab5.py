"""Лабораторная № 5. Генетический поиск, вариант 8."""
import argparse
import csv
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import mkdtemp

L = 4
LIMIT = (1 << L) - 1
PRESETS = [(4, .8, .05), (4, .4, .01), (4, .9, .15),
           (4, .4, .05), (4, .8, .01), (12, .8, .05)]


def fitness(b):
    # Эквивалент 1 - abs(2*x - 1), без погрешности сравнения симметричных точек.
    return (LIMIT - abs(2*b - LIMIT)) / LIMIT


def simulate(n, pc, pm, generations, seed, detailed=True):
    rng = Random(seed)
    population = [rng.randrange(LIMIT + 1) for _ in range(n)]
    rows, stats, log = [], [], []
    best, first = population[0], 0

    def record(message):
        if detailed:
            log.append(message)

    for g in range(generations + 1):
        scores = [fitness(b) for b in population]
        champion = population[scores.index(max(scores))]
        if fitness(champion) > fitness(best):
            best, first = champion, g
        stats.append((g, min(scores), mean(scores), max(scores)))
        if detailed:
            record(f"\nПоколение {g}. Оценка популяции")
            for i, b in enumerate(population, 1):
                rows.append((g, i, f"{b:04b}", b, b/LIMIT, fitness(b)))
                record(f"№{i}: {b:04b}, b={b}, x={b/LIMIT:.6f}, fitness={fitness(b):.6f}")
            record(f"min={min(scores):.6f}, среднее={mean(scores):.6f}, max={max(scores):.6f}")
        if g == generations:
            break

        children = []
        record(f"Получение поколения {g+1}")
        while len(children) < n:
            parents = []
            for _ in range(2):
                a, b = rng.sample(range(n), 2)
                winner = a if scores[a] >= scores[b] else b
                parents.append(population[winner])
                record(f"Турнир №{a+1} и №{b+1}: выбран родитель №{winner+1} ({population[winner]:04b})")
            left, right = parents
            if rng.random() < pc:
                cut = rng.randint(1, L-1)
                mask = (1 << (L-cut)) - 1
                left, right = (left & ~mask) | (right & mask), (right & ~mask) | (left & mask)
                record(f"Кроссовер после бита {cut}: потомки {left:04b}, {right:04b}")
            else:
                record(f"Без кроссовера: копии {left:04b}, {right:04b}")
            for child in (left, right):
                if len(children) == n:
                    break
                number = len(children) + 1
                original = child
                for bit in range(L):
                    if rng.random() < pm:
                        mask = 1 << (L-1-bit)
                        old = int(bool(child & mask))
                        child ^= mask
                        record(f"Мутация в особи №{number}, бит {bit+1}: {old} → {1-old}")
                if child == original:
                    record(f"Особь №{number}: без мутации")
                children.append(child)
        population = children
    return best, first, rows, stats, log


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def graph(path, stats):
    gmax = stats[-1][0]
    points = " ".join(f"{60+600*g/gmax:.2f},{230-200*v:.2f}" for g, _, _, v in stats)
    ticks = []
    for y in (0, .25, .5, .75, 1):
        pos = 230-200*y
        ticks.append(f'<path d="M60 {pos}H660" stroke="#ddd"/><text x="10" y="{pos+4}">{y:g}</text>')
    for g in sorted({round(gmax*i/5) for i in range(6)}):
        ticks.append(f'<text x="{60+600*g/gmax}" y="250" text-anchor="middle">{g}</text>')
    path.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" width="700" height="282">
<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14">
<text x="60" y="19">Максимальный fitness поколения</text>{"".join(ticks)}
<polyline fill="none" stroke="#2066a1" stroke-width="2.5" points="{points}"/>
<text x="325" y="274">Поколение</text></g></svg>''', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--pc", type=float, default=.8)
    parser.add_argument("--pm", type=float, default=.05)
    parser.add_argument("--g", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--series", action="store_true", help="шесть экспериментов и 30 повторов")
    args = parser.parse_args()
    if not (2 <= args.n <= 20 and 0 <= args.pc <= 1 and 0 <= args.pm <= 1 and args.g >= 30):
        parser.error("Требуются N от 2 до 20, pc и pm от 0 до 1, G от 30.")
    folder = Path(mkdtemp(prefix="lab5_results_", dir=Path.cwd()))
    configs = PRESETS if args.series else [(args.n, args.pc, args.pm)]
    summary = []
    for index, (n, pc, pm) in enumerate(configs, 1):
        out = folder / f"exp_{index}"
        out.mkdir()
        best, first, rows, stats, log = simulate(n, pc, pm, args.g, args.seed)
        caption = (f"N={n}, L=4, pc={pc}, pm={pm}, G={args.g}, seed={args.seed}")
        result = f"Лучшая: {best:04b}, x*={best/LIMIT:.6f}, f(x*)={fitness(best):.6f}, поколение {first}"
        print(caption, result, sep="\n")
        (out/"log.txt").write_text("\n".join([caption, *log, result]), encoding="utf-8")
        write_csv(out/"population.csv", ["Поколение","№","Хромосома","b","x","fitness"], rows)
        write_csv(out/"statistics.csv", ["Поколение","min","среднее","max"], stats)
        graph(out/"fitness.svg", stats)
        if args.series:
            repeats = []
            for seed in range(args.seed, args.seed+30):
                b, t, _, history, _ = simulate(n, pc, pm, args.g, seed, False)
                repeats.append((seed, f"{b:04b}", fitness(b), t, history[-1][-1]))
            write_csv(out/"repeats.csv", ["seed","Лучшая","fitness","Первое поколение лучшей","Конечный max"], repeats)
            hits = [r[3] for r in repeats if r[2] == fitness(7)]
            summary.append((index,n,pc,pm,len(hits),mean(hits) if hits else "",
                            mean(r[2] for r in repeats),mean(r[4] for r in repeats)))
    if summary:
        write_csv(folder/"summary.csv", ["№","N","pc","pm","Успехов из 30","Среднее поколение успеха",
                                         "Средний рекорд","Средний конечный max"], summary)
    print("Результаты:", folder)


if __name__ == "__main__":
    main()
