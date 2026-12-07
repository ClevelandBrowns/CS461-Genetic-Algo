"""Output: console tables, schedule files, CSV history, log file and charts."""

import csv
import os
from datetime import datetime

from data import ACTIVITIES, ROOMS, TIMES, FACILITATORS, ROOM, TIME, FAC
from fitness import score_breakdown, violations, evaluate

HEADER = f"{'Gen':>5}  {'Best':>8}  {'Average':>8}  {'Worst':>8}  {'Improve%':>9}  {'Mut.rate':>9}"


def format_generation(row: dict) -> str:
    imp = row["improvement_pct"]
    imp_s = "      --" if imp is None else f"{imp:8.2f}%"
    return (f"{row['generation']:>5}  {row['best']:8.3f}  {row['average']:8.3f}  "
            f"{row['worst']:8.3f}  {imp_s:>9}  {row['mutation_rate']:9.5f}")


def schedule_rows(schedule) -> list:
    """One dict per activity with readable values."""
    rows = []
    for a, gene in enumerate(schedule.tolist() if hasattr(schedule, "tolist") else schedule):
        room = ROOMS[gene[ROOM]]
        rows.append({
            "activity": ACTIVITIES[a].name,
            "enrollment": ACTIVITIES[a].enrollment,
            "time_index": gene[TIME],
            "time": TIMES[gene[TIME]],
            "room": room.name,
            "building": room.building,
            "capacity": room.capacity,
            "facilitator": FACILITATORS[gene[FAC]],
        })
    return rows


def _table(rows) -> str:
    head = f"{'Time':<6}  {'Activity':<8}  {'Room':<11}  {'Cap':>4}  {'Enr':>4}  {'Facilitator':<11}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['time']:<6}  {r['activity']:<8}  {r['room']:<11}  "
                     f"{r['capacity']:>4}  {r['enrollment']:>4}  {r['facilitator']:<11}")
    return "\n".join(lines)


def format_schedule(schedule, order: str = "time", group: str = None, limit: int = None) -> str:
    """order: "time" or "activity"; group: None, "building" or "facilitator"."""
    rows = schedule_rows(schedule)
    if order == "time":
        rows.sort(key=lambda r: (r["time_index"], r["activity"]))
    elif order == "activity":
        rows.sort(key=lambda r: r["activity"])
    else:
        raise ValueError(f"unknown order: {order}")
    if limit is not None:
        rows = rows[:limit]
    if group is None:
        return _table(rows)
    if group not in ("building", "facilitator"):
        raise ValueError(f"unknown group: {group}")
    out = []
    for key in sorted({r[group] for r in rows}):
        sub = [r for r in rows if r[group] == key]
        out.append(f"== {key} ({len(sub)}) ==\n{_table(sub)}")
    return "\n\n".join(out)


def format_breakdown(schedule, extras=False) -> str:
    b = score_breakdown(schedule, extras)
    lines = [f"  {k:<24} {v:+.2f}" for k, v in b.items() if v or k not in ("time_preference", "equipment")]
    lines.append(f"  {'TOTAL':<24} {sum(b.values()):+.2f}")
    return "\n".join(lines)


def format_violations(schedule) -> str:
    return "\n".join(f"  {k:<26} {v}" for k, v in violations(schedule).items())


def write_schedule_file(path: str, result, cfg) -> None:
    s = result.best_schedule
    parts = [
        "CS 461 Program 2 - Genetic Algorithm Activity Schedule",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Population: {cfg.population_size}   Final mutation rate: {cfg.mutation_rate}   "
        f"Generations: {result.generations}   Seed: {cfg.seed}   Optional rules: {cfg.extras}",
        f"Best fitness: {evaluate(s, cfg.extras):.3f}",
        "",
        "Schedule by time", format_schedule(s, "time"),
        "",
        "Schedule by activity", format_schedule(s, "activity"),
        "",
        "Grouped by building", format_schedule(s, "time", group="building"),
        "",
        "Grouped by facilitator", format_schedule(s, "time", group="facilitator"),
        "",
        "Fitness breakdown", format_breakdown(s, cfg.extras),
        "",
        "Constraint violations", format_violations(s),
    ]
    _ensure_dir(path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts) + "\n")


def write_history_csv(path: str, history: list) -> None:
    _ensure_dir(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["generation", "best", "average", "worst", "improvement_pct", "mutation_rate"])
        for r in history:
            imp = "" if r["improvement_pct"] is None else f"{r['improvement_pct']:.4f}"
            w.writerow([r["generation"], f"{r['best']:.4f}", f"{r['average']:.4f}",
                        f"{r['worst']:.4f}", imp, r["mutation_rate"]])


class GenerationLog:
    """Timestamped log of the best fitness and best schedule of every generation."""

    def __init__(self, path: str):
        _ensure_dir(path)
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, row: dict) -> None:
        genes = "; ".join(
            f"{r['activity']}@{r['time']}/{r['room']}/{r['facilitator']}"
            for r in schedule_rows(row["best_schedule"]))
        self.fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S.%f} gen={row['generation']} "
                      f"best={row['best']:.3f} avg={row['average']:.3f} | {genes}\n")

    def close(self):
        self.fh.close()


def plot_terminal(history: list) -> None:
    import plotext as plt
    gens = [r["generation"] for r in history]
    plt.clear_figure()
    plt.plot(gens, [r["best"] for r in history], label="best")
    plt.plot(gens, [r["average"] for r in history], label="average")
    plt.plot(gens, [r["worst"] for r in history], label="worst")
    plt.title("Fitness over generations")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.plotsize(100, 25)
    plt.show()


def plot_png(path: str, history: list, title: str = "Fitness over generations") -> bool:
    """Save a PNG chart; returns False if matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    gens = [r["generation"] for r in history]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gens, [r["best"] for r in history], label="Best")
    ax.plot(gens, [r["average"] for r in history], label="Average")
    ax.plot(gens, [r["worst"] for r in history], label="Worst")
    ax.set(title=title, xlabel="Generation", ylabel="Fitness")
    ax.grid(alpha=0.3)
    ax.legend()
    _ensure_dir(path)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return True


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
