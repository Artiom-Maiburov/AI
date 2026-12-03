from dataclasses import dataclass
from math import inf
from random import Random
from statistics import median
from timeit import repeat

DEPTH = 7
SEED = 8


@dataclass
class SearchStats:
    nodes: int = 0
    leaves: int = 0
    cutoffs: int = 0


def build_tree(depth, seed):
    """Строит полное двоичное дерево с корнем в позиции 1."""
    leaf_start = 2 ** depth
    tree = [None] * (2 * leaf_start)
    rng = Random(seed)
    for index in range(leaf_start, len(tree)):
        tree[index] = rng.randint(-9, 9)

    # Последнее значение в каждой группе из восьми равно соседнему.
    for index in range(leaf_start + 7, len(tree), 8):
        tree[index] = tree[index - 1]
    return tree


def children(node, right_first):
    left = 2 * node
    right = left + 1
    return (right, left) if right_first else (left, right)


def minimax(tree, node, depth, maximizing, right_first, stats):
    """Возвращает оценку узла и индекс выбранного ребёнка."""
    stats.nodes += 1
    if depth == 0:
        stats.leaves += 1
        return tree[node], None

    best = -inf if maximizing else inf
    best_child = None
    for child in children(node, right_first):
        value, _ = minimax(tree, child, depth - 1, not maximizing, right_first, stats)
        if (maximizing and value > best) or (not maximizing and value < best):
            best, best_child = value, child
    return best, best_child


def alpha_beta(tree, node, depth, maximizing, right_first, stats, alpha=-inf, beta=inf):
    """Ищет минимаксную оценку с отсечением ветвей."""
    stats.nodes += 1
    if depth == 0:
        stats.leaves += 1
        return tree[node], None

    best = -inf if maximizing else inf
    best_child = None
    first, second = children(node, right_first)
    for child in (first, second):
        value, _ = alpha_beta(
            tree, child, depth - 1, not maximizing, right_first, stats, alpha, beta
        )
        if (maximizing and value > best) or (not maximizing and value < best):
            best, best_child = value, child

        if maximizing:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)

        if alpha >= beta and child == first:
            stats.cutoffs += 1
            break
    return best, best_child


def main():
    tree = build_tree(DEPTH, SEED)
    left, right = (
        minimax(tree, node, DEPTH - 1, False, False, SearchStats())[0]
        for node in (2, 3)
    )
    print(f"Глубина: {DEPTH}, ширина ветвления: 2, seed: {SEED}")
    print(f"Оценки ходов корня: L = {left}, R = {right}")
    print("Алгоритм      Порядок  Оценка  Ход  Узлы  Листья  Отсечения  Время, мкс")
    for right_first in (False, True):
        for algorithm in (minimax, alpha_beta):
            stats = SearchStats()
            value, child = algorithm(tree, 1, DEPTH, True, right_first, stats)
            times = repeat(
                lambda: algorithm(tree, 1, DEPTH, True, right_first, SearchStats()),
                repeat=7,
                number=1000,
            )
            order = "R→L" if right_first else "L→R"
            move = "L" if child == 2 else "R"
            micros = median(times) * 1_000_000 / 1000
            print(
                f"{algorithm.__name__:<13} {order:^7} {value:>6} {move:^5}"
                f"{stats.nodes:>5} {stats.leaves:>7} {stats.cutoffs:>10} {micros:>11.2f}"
            )


if __name__ == "__main__":
    main()
