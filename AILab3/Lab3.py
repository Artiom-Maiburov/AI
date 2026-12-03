"""Лабораторная № 3. Boids для пешеходов в двух коридорах."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from math import floor, hypot
from random import Random


@dataclass(frozen=True)
class Settings:
    width: float = 22.0
    height: float = 10.0
    corridor_start: float = 12.0
    lane_centers: tuple = (2.5, 7.5)
    door_width: float = 2.4
    radius: float = 0.18
    pedestrians: int = 48
    seed: int = 3
    neighbor_radius: float = 2.0
    separation_radius: float = 0.72
    preferred_speed: float = 1.35
    max_speed: float = 1.65
    max_acceleration: float = 3.0
    cohesion_weight: float = 0.16
    alignment_weight: float = 0.65
    separation_weight: float = 2.4
    goal_weight: float = 2.1
    dt: float = 0.05
    max_steps: int = 2400
    cell_size: float = 1.5
    crowd_threshold: int = 4


SCENARIOS = {
    "base": ("Базовый", Settings()),
    "narrow": ("Узкие проходы", Settings(door_width=1.2)),
    "separation": ("Усиленное разделение", Settings(separation_weight=4.8)),
}


@dataclass
class Pedestrian:
    number: int
    x: float
    y: float
    vx: float
    vy: float
    lane: int
    exit_time: float | None = None


def limit(x, y, maximum):
    length = hypot(x, y)
    if length > maximum:
        scale = maximum / length
        return x * scale, y * scale
    return x, y


class Simulation:
    def __init__(self, settings):
        self.settings = settings
        self.steps = 0
        self.exit_log = []
        self.peak_cell = 0
        self.crowded_cells_steps = 0
        rng = Random(settings.seed)
        positions = [
            (1.1 + col * 0.86, 0.95 + row * 0.9)
            for col in range(11)
            for row in range(10)
        ]
        rng.shuffle(positions)
        self.active = []
        for number, (x, y) in enumerate(positions[:settings.pedestrians], start=1):
            x += rng.uniform(-0.11, 0.11)
            y += rng.uniform(-0.11, 0.11)
            lane = min(range(len(settings.lane_centers)),
                       key=lambda i: abs(settings.lane_centers[i] - y))
            self.active.append(Pedestrian(number, x, y, rng.uniform(0.1, 0.4),
                                          rng.uniform(-0.15, 0.15), lane))
        self.total = len(self.active)
        self.density = self.count_density()
        self.peak_cell = max(self.density.values(), default=0)

    @property
    def time(self):
        return self.steps * self.settings.dt

    @property
    def finished(self):
        return not self.active or self.steps >= self.settings.max_steps

    @property
    def group_time(self):
        return self.exit_log[-1][2] if not self.active and self.exit_log else None

    def count_density(self):
        size = self.settings.cell_size
        return Counter((floor(p.x / size), floor(p.y / size)) for p in self.active)

    def walkable(self, x, y, lane):
        s = self.settings
        if x < s.radius or not s.radius <= y <= s.height - s.radius:
            return False
        if x + s.radius <= s.corridor_start:
            return True
        half_clearance = s.door_width / 2 - s.radius
        return abs(y - s.lane_centers[lane]) <= half_clearance

    def steering(self, agent):
        s = self.settings
        count = 0
        cx = cy = ax = ay = sx = sy = 0.0
        for other in self.active:
            if other is agent:
                continue
            dx, dy = other.x - agent.x, other.y - agent.y
            distance_sq = dx * dx + dy * dy
            if distance_sq > s.neighbor_radius ** 2:
                continue
            # За перегородкой и по соседнему коридору соседей не учитываем.
            if agent.lane != other.lane and max(agent.x, other.x) > s.corridor_start:
                continue
            count += 1
            cx += dx
            cy += dy
            ax += other.vx - agent.vx
            ay += other.vy - agent.vy
            if distance_sq < s.separation_radius ** 2:
                distance = distance_sq ** 0.5
                if distance:
                    repel = (1 - distance / s.separation_radius) / distance
                    sx -= dx * repel
                    sy -= dy * repel
                else:
                    sx += 1 if agent.number < other.number else -1

        if count:
            cx, cy, ax, ay = cx / count, cy / count, ax / count, ay / count

        # Сначала цель за входом в свой коридор, затем за внешней дверью.
        entry_target = s.corridor_start + 0.55
        target_x = entry_target if agent.x < s.corridor_start else s.width + 1
        dx, dy = target_x - agent.x, s.lane_centers[agent.lane] - agent.y
        goal_speed = s.preferred_speed / hypot(dx, dy)
        gx, gy = dx * goal_speed - agent.vx, dy * goal_speed - agent.vy

        return limit(
            s.cohesion_weight * cx + s.alignment_weight * ax
            + s.separation_weight * sx + s.goal_weight * gx,
            s.cohesion_weight * cy + s.alignment_weight * ay
            + s.separation_weight * sy + s.goal_weight * gy,
            s.max_acceleration,
        )

    def step(self):
        if self.finished:
            return
        s = self.settings
        accelerations = [self.steering(p) for p in self.active]
        velocities = [
            limit(p.vx + ax * s.dt, p.vy + ay * s.dt, s.max_speed)
            for p, (ax, ay) in zip(self.active, accelerations)
        ]
        remaining = []
        exits = []
        for p, (vx, vy) in zip(self.active, velocities):
            nx, ny = p.x + vx * s.dt, p.y + vy * s.dt
            # Проверка по осям позволяет двигаться вдоль стены.
            if not self.walkable(nx, p.y, p.lane):
                nx, vx = p.x, 0.0
            if not self.walkable(nx, ny, p.lane):
                ny, vy = p.y, 0.0
            if nx >= s.width:
                fraction = (s.width - p.x) / (nx - p.x)
                p.exit_time = self.time + fraction * s.dt
                exits.append((p.number, p.lane + 1, p.exit_time))
            else:
                p.x, p.y, p.vx, p.vy = nx, ny, vx, vy
                remaining.append(p)

        self.steps += 1
        self.active = remaining
        self.exit_log.extend(sorted(exits, key=lambda item: (item[2], item[0])))
        self.density = self.count_density()
        self.peak_cell = max(self.peak_cell, max(self.density.values(), default=0))
        self.crowded_cells_steps += sum(
            count >= s.crowd_threshold for count in self.density.values()
        )


def run_headless(key):
    name, settings = SCENARIOS[key]
    sim = Simulation(settings)
    while not sim.finished:
        sim.step()
    print(f"{name}: вышли {len(sim.exit_log)}/{sim.total}")
    for number, door, time in sorted(sim.exit_log):
        print(f"{number:02d}  выход {door}  {time:6.2f} с")
    first = f"{sim.exit_log[0][2]:.2f} с" if sim.exit_log else "—"
    group = f"{sim.group_time:.2f} с" if sim.group_time is not None else "не все вышли"
    print(f"Первый выход: {first}; время группы: {group}")
    print(f"Пик в ячейке: {sim.peak_cell}; ячейки-шаги скопления: {sim.crowded_cells_steps}")


def main():
    parser = ArgumentParser(description="Симуляция пешеходов по алгоритму Boids")
    parser.add_argument("--scenario", choices=SCENARIOS, default="base")
    parser.add_argument("--headless", action="store_true", help="прогон без окна")
    parser.add_argument("--browser", action="store_true", help="открыть анимацию в браузере")
    args = parser.parse_args()
    if args.headless:
        run_headless(args.scenario)
    elif args.browser:
        run_browser(args.scenario)
    else:
        run_window(args.scenario)


class BoidsWindow:
    def __init__(self, root, tk, ttk, initial):
        self.root = root
        self.tk = tk
        self.sim = Simulation(SCENARIOS[initial][1])
        self.running = True
        self.logged = 0
        root.title("Boids — движение пешеходов")
        root.geometry("1100x610")
        root.minsize(800, 460)
        root.configure(background="#eef2f6")

        ttk.Style().theme_use("clam")
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Движение пешеходов", font=("Segoe UI", 19, "bold")).pack(anchor="w")

        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=(12, 10))
        ttk.Label(controls, text="Сценарий").pack(side="left")
        self.names = {name: key for key, (name, _) in SCENARIOS.items()}
        self.scenario = ttk.Combobox(controls, values=list(self.names),
                                     state="readonly", width=24)
        self.scenario.set(SCENARIOS[initial][0])
        self.scenario.pack(side="left", padx=(8, 14))
        self.scenario.bind("<<ComboboxSelected>>", self.reset)
        self.pause_button = ttk.Button(controls, text="Пауза", command=self.toggle)
        self.pause_button.pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="Сброс", command=self.reset).pack(side="left")
        ttk.Label(controls, text="Темп").pack(side="left", padx=(15, 6))
        self.speed = ttk.Combobox(controls, values=("1×", "2×", "4×"),
                                  state="readonly", width=4)
        self.speed.current(0)
        self.speed.pack(side="left")

        self.status = ttk.Label(frame, font=("Segoe UI", 11, "bold"))
        self.status.pack(anchor="w", pady=(0, 8))
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True)

        sidebar = ttk.Frame(body, width=212)
        sidebar.pack(side="right", fill="y", padx=(12, 0))
        ttk.Label(sidebar, text="Журнал выхода").pack(anchor="w", pady=(0, 6))
        journal = ttk.Frame(sidebar)
        journal.pack(fill="both", expand=True)
        self.log = tk.Listbox(journal, width=23, height=10, font=("Consolas", 11),
                              borderwidth=0, background="white", foreground="#17283b")
        scrollbar = ttk.Scrollbar(journal, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.canvas = tk.Canvas(body, background="#e0e8ee", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        ttk.Label(frame, text="Синий и бирюзовый — группы выходов   "
                              "Оранжевый — скопление (≥ 4 человек в ячейке)   "
                              "Зелёный — выход").pack(anchor="w", pady=(9, 0))
        self.tick()

    def toggle(self):
        if not self.sim.finished:
            self.running = not self.running
            self.pause_button.configure(text="Пауза" if self.running else "Продолжить")

    def reset(self, event=None):
        self.sim = Simulation(SCENARIOS[self.names[self.scenario.get()]][1])
        self.log.delete(0, self.tk.END)
        self.logged = 0
        self.running = True
        self.pause_button.configure(text="Пауза", state="normal")
        self.draw()

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 100 or height < 100:
            return
        sim, s = self.sim, self.sim.settings
        scale = min((width - 50) / s.width, (height - 68) / s.height)
        ox = (width - s.width * scale) / 2
        oy = (height - s.height * scale) / 2

        def box(x1, y1, x2, y2, color):
            canvas.create_rectangle(ox + x1 * scale, oy + y1 * scale,
                                    ox + x2 * scale, oy + y2 * scale,
                                    fill=color, outline="")

        right = ox + s.width * scale
        bottom = oy + s.height * scale
        box(0, 0, s.width, s.height, "#fafcfe")
        size = s.cell_size
        for (col, row), count in sim.density.items():
            if count >= s.crowd_threshold:
                color = "#ffc184" if count < 6 else "#ed8d45"
                box(col * size, row * size, min(s.width, (col + 1) * size),
                    min(s.height, (row + 1) * size), color)

        half = s.door_width / 2
        last = 0
        for center in s.lane_centers:
            box(s.corridor_start, last, s.width, center - half, "#35495a")
            last = center + half
        box(s.corridor_start, last, s.width, s.height, "#35495a")
        canvas.create_line(ox, oy, right, oy, fill="#35495a", width=3)
        canvas.create_line(ox, bottom, right, bottom, fill="#35495a", width=3)
        canvas.create_line(ox, oy, ox, bottom, fill="#35495a", width=3)
        canvas.create_text(ox + 6, oy - 13, anchor="w", text="Зал ожидания",
                           fill="#253d50", font=("Segoe UI", 10, "bold"))
        for index, center in enumerate(s.lane_centers, start=1):
            y = oy + center * scale
            canvas.create_line(right, y - half * scale, right, y + half * scale,
                               fill="#16855d", width=5)
            canvas.create_text(right - 7, y - half * scale - 9, anchor="e",
                               text=f"Выход {index}", fill="white", font=("Segoe UI", 9, "bold"))

        for p in sim.active:
            x, y, r = ox + p.x * scale, oy + p.y * scale, s.radius * scale
            color = ("#245cc8", "#087e82")[p.lane % 2]
            canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="white")

        status = (f"Время: {sim.time:.2f} с     "
                  f"Вышли: {len(sim.exit_log)} / {sim.total}     "
                  f"Пик в ячейке: {sim.peak_cell}")
        if sim.group_time is not None:
            status += f"     Время группы: {sim.group_time:.2f} с"
        elif sim.finished:
            status += "     Лимит достигнут, вышли не все"
        self.status.configure(text=status)

    def tick(self):
        if self.running and not self.sim.finished:
            for _ in range(int(self.speed.get()[0])):
                self.sim.step()
            for number, door, time in self.sim.exit_log[self.logged:]:
                self.log.insert(self.tk.END, f"#{number:02d}  В{door}  {time:6.2f} с")
            if self.logged != len(self.sim.exit_log):
                self.log.see(self.tk.END)
                self.logged = len(self.sim.exit_log)
            self.draw()
        if self.sim.finished:
            self.pause_button.configure(state="disabled")
        delay_ms = round(self.sim.settings.dt * 1000)
        self.root.after(delay_ms, self.tick)


def run_window(scenario):
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError:
        print("Tkinter недоступен. Открываю анимацию в браузере.")
        run_browser(scenario)
        return
    try:
        root = tk.Tk()
    except tk.TclError:
        print("Tkinter не открыл окно. Открываю анимацию в браузере.")
        run_browser(scenario)
        return
    BoidsWindow(root, tk, ttk, scenario)
    root.mainloop()


BROWSER_PAGE = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Boids — движение пешеходов</title>
<style>
  * { box-sizing: border-box }
  body { margin: 0; background: #eef2f6; color: #17283b; font: 16px system-ui, sans-serif }
  main { max-width: 1150px; margin: auto; padding: 24px }
  h1 { margin: 0 0 18px; font-size: 28px }
  .controls { display: flex; gap: 12px; flex-wrap: wrap; align-items: center }
  select, button { font: inherit; padding: 5px 9px; color: inherit }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 190px; gap: 12px }
  canvas { width: 100%; height: auto; display: block; background: #fafcfe }
  aside { background: white; padding: 12px; min-width: 0 }
  h2 { margin: 0 0 8px; font-size: 16px }
  pre { margin: 0; height: 285px; max-height: 45vw; overflow: auto; font-size: 13px }
  @media (max-width: 650px) { .layout { grid-template-columns: 1fr } }
</style>
<main>
  <h1>Движение пешеходов</h1>
  <div class="controls">
    <label>Сценарий <select id="scenario"></select></label>
    <button id="pause">Пауза</button>
    <button id="reset">Сброс</button>
    <label>Темп <select id="speed"><option value="1">1×<option value="2">2×<option value="4">4×</select></label>
  </div>
  <p id="status"></p>
  <div class="layout">
    <canvas id="map" width="924" height="420" aria-label="Карта движения пешеходов"></canvas>
    <aside><h2>Журнал выхода</h2><pre id="log"></pre></aside>
  </div>
  <p>Синий и бирюзовый — группы выходов. Оранжевый — скопления. Зелёный — выход.</p>
</main>
<script>
"use strict";
const runs = __RUNS__;
const initial = __INITIAL__;
const scenario = document.getElementById("scenario");
const speed = document.getElementById("speed");
const pause = document.getElementById("pause");
const status = document.getElementById("status");
const journal = document.getElementById("log");
const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
for (const [key, run] of Object.entries(runs)) {
  scenario.add(new Option(run.name, key));
}
scenario.value = initial;
let index = 0;
let playing = true;
let logged = -1;

function render() {
  const run = runs[scenario.value];
  const [agents, density, peak, exited] = run.frames[index];
  const {width, height, corridor_start, lane_centers, door_width, radius, cell_size} = run.settings;
  const scale = Math.min(canvas.width / width, canvas.height / height);
  const ox = (canvas.width - width * scale) / 2;
  const oy = (canvas.height - height * scale) / 2;
  const box = (x, y, w, h, color) => {
    ctx.fillStyle = color;
    ctx.fillRect(ox + x * scale, oy + y * scale, w * scale, h * scale);
  };
  box(0, 0, width, height, "#fafcfe");
  for (const [col, row, count] of density) {
    const x = col * cell_size;
    const y = row * cell_size;
    box(x, y, Math.min(cell_size, width - x), Math.min(cell_size, height - y),
        count >= 6 ? "#ed8d45" : "#ffc184");
  }
  const half = door_width / 2;
  let last = 0;
  for (const center of lane_centers) {
    box(corridor_start, last, width - corridor_start, center - half - last, "#35495a");
    box(width - 0.12, center - half, 0.12, door_width, "#16855d");
    last = center + half;
  }
  box(corridor_start, last, width - corridor_start, height - last, "#35495a");
  ctx.strokeStyle = "#35495a";
  ctx.strokeRect(ox + 0.5, oy + 0.5, width * scale - 1, height * scale - 1);
  for (const [x, y, lane] of agents) {
    ctx.fillStyle = lane === 0 ? "#245cc8" : "#087e82";
    ctx.beginPath();
    ctx.arc(ox + x * scale, oy + y * scale, radius * scale, 0, Math.PI * 2);
    ctx.fill();
  }

  const complete = index === run.frames.length - 1;
  status.textContent = `Время: ${(index * run.settings.dt).toFixed(2)} с · Вышли: ${exited}/${run.total} · Пик в ячейке: ${peak}`;
  if (complete) {
    status.textContent += run.group === null ? " · Достигнут лимит времени"
        : ` · Время группы: ${run.group.toFixed(2)} с`;
  }
  if (logged !== exited) {
    journal.textContent = run.log.slice(0, exited).map(([number, door, t]) =>
      `#${String(number).padStart(2, "0")}  В${door}  ${t.toFixed(2)} с`).join("\\n");
    journal.scrollTop = journal.scrollHeight;
    logged = exited;
  }
  pause.disabled = complete;
  pause.textContent = playing ? "Пауза" : "Продолжить";
}
function reset() {
  index = 0;
  playing = true;
  logged = -1;
  render();
}
scenario.addEventListener("change", reset);
document.getElementById("reset").addEventListener("click", reset);
pause.addEventListener("click", () => { playing = !playing; render(); });
render();
setInterval(() => {
  const last = runs[scenario.value].frames.length - 1;
  if (playing && index < last) {
    index = Math.min(index + Number(speed.value), last);
    render();
  }
}, runs[initial].settings.dt * 1000);
</script>
</html>
"""


def run_browser(initial):
    import json
    import webbrowser
    from dataclasses import asdict
    from pathlib import Path

    runs = {}
    for key, (name, settings) in SCENARIOS.items():
        sim = Simulation(settings)
        frames = []
        while True:
            agents = [(round(p.x, 3), round(p.y, 3), p.lane) for p in sim.active]
            density = [(col, row, count) for (col, row), count in sim.density.items()
                       if count >= settings.crowd_threshold]
            frames.append((agents, density, sim.peak_cell, len(sim.exit_log)))
            if sim.finished:
                break
            sim.step()
        runs[key] = {
            "name": name,
            "settings": asdict(settings),
            "frames": frames,
            "log": sim.exit_log,
            "total": sim.total,
            "group": sim.group_time,
        }
    page = BROWSER_PAGE.replace("__RUNS__", json.dumps(runs, separators=(",", ":")))
    page = page.replace("__INITIAL__", json.dumps(initial))
    path = Path(__file__).resolve().with_name("lab3_boids_animation.html")
    path.write_text(page, encoding="utf-8")
    print(f"Анимация сохранена: {path}")
    print("Если браузер не открылся автоматически, откройте этот HTML-файл.")
    webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
