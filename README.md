# CS 461 Program 2 – Genetic Algorithm Activity Scheduler

VIDEO:
https://umsystem.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=98b25d12-ae65-48cd-9be3-b519008445eb


Builds a schedule for the Seminar Learning Association's 11 activities (room,
time and facilitator for each) using a genetic algorithm.

## Setup

Python 3.9+ (developed on 3.13).

```
python -m pip install -r requirements.txt
```

## Run

```
python main.py                    # N=500, mutation rate 0.01
python main.py --seed 42          # reproducible run
python main.py --tune --seed 42   # halve the mutation rate while results improve
python main.py --extras           # add the optional fitness rules
python main.py --help             # all options
```

Useful options: `--population`, `--mutation-rate`, `--min-gens`, `--threshold`,
`--elite`, `--crossover uniform|single`, `--order time|activity`, `--show 6`,
`--every 10` (print every 10th generation), `--no-plot`.

## Output

Console: best / average / worst fitness and the generation-to-generation
improvement for every generation, the best schedule, a fitness breakdown,
constraint-violation counts, and a terminal line chart (plotext).

Files in `output/`:

| File | Contents |
|---|---|
| `schedule.txt` | best schedule: by time, by activity, by building, by facilitator, fitness breakdown, violations |
| `fitness_history.csv` | best, average, worst, improvement % and mutation rate per generation |
| `generation_log.txt` | timestamped best fitness and best schedule of every generation |
| `fitness_plot.png` | best / average / worst fitness over generations |
| `mutation_tuning.csv` | (with `--tune`) results for each mutation rate tried |

## Tests

```
python -m unittest -v test_ga
```

The tests check the problem data, every fitness rule against hand-computed
values, the GA operators (softmax, crossover, mutation, parents never
modified), the stopping rule (≥ 100 generations and < 1 % average
improvement), reproducibility with a seed, and an end-to-end run that writes
the output files.

## Design

| File | Role |
|---|---|
| `data.py` | activities, rooms, times, facilitators (Appendix A) |
| `fitness.py` | fitness function, split into named components; violation counts |
| `ga.py` | population, softmax selection, crossover, mutation, main loop, mutation-rate tuning |
| `report.py` | console tables, schedule/CSV/log files, charts |
| `main.py` | command-line entry point |

- A schedule is an 11 × 3 integer array: (room, time, facilitator) per activity.
  Initial values and mutations are drawn uniformly from each variable's full
  domain; the preferred/other facilitator lists are used only for scoring.
- Random numbers come from NumPy's PCG64DXSM generator.
- Parents are chosen with probabilities from softmax over fitness. Each pair
  produces two children (uniform crossover by default). Children are built in
  a new array, so the parent population is never modified; mutation is then
  applied to the children only.
- The best 2 schedules are carried over unchanged (elitism, `--elite`), so the
  best fitness never decreases.
- The run stops once at least 100 generations have run and the average
  fitness improved by less than 1 % over the previous generation.

### Interpretations of the rubric

- Appendix A says "7 Rooms" but lists 9; all 9 are used.
- SLA449 lists Zeldin as both preferred and other; Zeldin scores as preferred.
- Dr. Tyler: the "< 3 activities" penalty is waived only when he oversees
  fewer than 2 activities (the literal wording); with exactly 2 he is penalised.
- "Facilitator scheduled for consecutive time slots: same rules as SLA
  101/191": implemented as the Roman/Beach building penalty (-0.4) when one
  facilitator's two consecutive activities are split between a Roman/Beach
  room and any other building (once per pair).
- With slots from 10 AM to 3 PM, "more than 4 hours apart" only happens for
  10 AM and 3 PM.
- Improvement % is `(avg - prev_avg) / |prev_avg| × 100`, because fitness can
  be negative.
