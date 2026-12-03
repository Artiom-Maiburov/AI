import sys
print(sys.executable, flush=True)

"""Настольная нечёткая модель Мамдани для цен на энергию."""
import sys
from math import isfinite

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QTabWidget,
)


def three(x):
    """Левое плечо, треугольник и правое плечо на шкале 0–100."""
    x = np.asarray(x)
    return (np.clip(1 - x / 50, 0, 1), 1 - abs(x - 50) / 50,
            np.clip((x - 50) / 50, 0, 1))


Y = np.linspace(-10, 10, 401)
OUTPUT = three((Y + 10) * 5)
LABELS = ("снижение", "стабильность", "рост")


def infer(demand, supply, inflation):
    # Массивы допустимы: те же правила строят графики и отдельный прогноз.
    dl, dm, dh = three(demand)
    sl, sm, sh = three(supply)
    high = np.asarray(inflation) / 20
    low = 1 - high
    AND, OR = np.minimum, np.maximum
    rules = [
        (AND(dl, AND(sh, low)), 0),
        (AND(dm, AND(sh, low)), 0),
        (AND(dl, AND(sm, low)), 1),
        (AND(dm, AND(sm, low)), 1),
        (AND(OR(AND(dl, sl), AND(dh, sh)), low), 1),
        (AND(dm, sl), 2),
        (AND(dh, sl), 2),
        (0.55 * AND(dh, sm), 2),
        (high, 2),
        (AND(dh, high), 2),
    ]
    shape = np.broadcast(demand, supply, inflation).shape
    aggregate = np.zeros((*shape, len(Y)))
    for strength, term in rules:
        clipped = np.minimum(np.asarray(strength)[..., None], OUTPUT[term])
        aggregate = np.maximum(aggregate, clipped)
    # Интегрирование по равномерной сетке методом трапеций.
    weights = aggregate.copy()
    weights[..., [0, -1]] *= 0.5
    forecast = (weights * Y).sum(axis=-1) / weights.sum(axis=-1)
    return forecast, aggregate


def parse(text, maximum, label):
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{label} — введите число.") from None
    if not isfinite(value) or not 0 <= value <= maximum:
        raise ValueError(f"{label} — допустимый диапазон от 0 до {maximum}.")
    return value


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Прогноз изменения цен на энергию")
        self.resize(1050, 700)
        layout = QVBoxLayout(self)
        form = QHBoxLayout()
        layout.addLayout(form)
        self.fields = []
        for name, value in zip(("Спрос (0–100)", "Предложение (0–100)", "Инфляция (0–20 %)"),
                               ("65", "50", "5")):
            form.addWidget(QLabel(name))
            field = QLineEdit(value)
            field.returnPressed.connect(self.calculate)
            form.addWidget(field)
            self.fields.append(field)
        button = QPushButton("Рассчитать")
        button.clicked.connect(self.calculate)
        form.addWidget(button)
        self.result = QLabel()
        layout.addWidget(self.result)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.figures = []
        for title in ("Функции принадлежности", "Спрос и предложение", "Сценарии инфляции"):
            figure = Figure(figsize=(8, 5), constrained_layout=True)
            self.tabs.addTab(FigureCanvasQTAgg(figure), title)
            self.figures.append(figure)
        self.calculate()

    def calculate(self):
        try:
            d, s, i = [parse(f.text(), maximum, label) for f, maximum, label in
                       zip(self.fields, (100, 100, 20), ("Спрос", "Предложение", "Инфляция"))]
        except ValueError as error:
            self.result.setText(str(error))
            self.tabs.setEnabled(False)
            return
        self.tabs.setEnabled(True)
        value, aggregate = infer(d, s, i)
        term = LABELS[np.argmax(three((value + 10) * 5))]
        self.result.setText(f"Изменение цены: {value:+.2f} %   •   Прогноз: {term}")
        membership, surface, scenario = self.figures
        for figure in self.figures:
            figure.clear()
        axes = membership.subplots(2, 2).flatten()
        x = np.linspace(0, 100, 101)
        for ax, axis, curves, labels, title, mark in zip(
            axes, (x, x, x / 5, Y),
            (three(x), three(x), (1-x/100, x/100), OUTPUT),
            (("низкий", "средний", "высокий"), ("низкое", "нормальное", "высокое"),
             ("низкая", "высокая"), LABELS),
            ("Спрос, баллы", "Предложение, баллы", "Инфляция, %", "Изменение цены, %"),
            (d, s, i, value),
        ):
            for curve, label in zip(curves, labels):
                ax.plot(axis, curve, label=label)
            ax.axvline(mark, color="black", linestyle=":")
            ax.set(xlabel=title, ylabel="Степень μ", ylim=(0, 1.05))
            ax.legend(fontsize=8)
        axes[-1].fill_between(Y, aggregate, color="grey", alpha=0.35)
        grid = np.linspace(0, 100, 31)
        D, S = np.meshgrid(grid, grid)
        ax = surface.subplots()
        colors = ax.pcolormesh(D, S, infer(D, S, i)[0], shading="auto",
                               cmap="coolwarm", vmin=-7, vmax=7)
        surface.colorbar(colors, ax=ax, label="Изменение цены, %")
        ax.plot(d, s, "ko", label="Текущие значения")
        ax.legend()
        ax.set(xlabel="Спрос, баллы", ylabel="Предложение, баллы",
               title=f"Прогноз при инфляции {i:g} %", xlim=(0,100), ylim=(0,100))
        ax = scenario.subplots()
        rates = np.linspace(0, 20, 101)
        ax.plot(rates, infer(d, s, rates)[0])
        ax.plot(i, value, "ro", label="Текущий сценарий")
        ax.legend()
        ax.grid(alpha=0.25)
        ax.set(xlabel="Инфляция, %", ylabel="Изменение цены, %",
               title=f"Спрос {d:g} и предложение {s:g} фиксированы")
        for figure in self.figures:
            figure.canvas.draw_idle()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec_())
