"""CS 461 Program 2 - Genetic Algorithm activity scheduler (command line).

Examples:
    python main.py                       # default run, N=500, rate 0.01
    python main.py --seed 42 --tune      # halve the mutation rate until stable
    python main.py --extras              # include the optional fitness rules
"""

import argparse
import csv
import os
import time

import report
from ga import GAConfig, run, tune_mutation_rate


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Genetic algorithm activity scheduler")
    p.add_argument("--population", type=int, default=500, help="population size N (>= 250)")
    p.add_argument("--mutation-rate", type=float, default=0.01, help="mutation rate lambda")
    p.add_argument("--min-gens", type=int, default=100, help="minimum generations")
    p.add_argument("--max-gens", type=int, default=1000, help="safety cap on generations")
    p.add_argument("--threshold", type=float, default=1.0,
                   help="stop when avg improvement %% drops below this (after min gens)")
    p.add_argument("--elite", type=int, default=2, help="best schedules kept unchanged each gen")
    p.add_argument("--crossover", choices=("uniform", "single"), default="uniform")
    p.add_argument("--temperature", type=float, default=1.0, help="softmax temperature")
    p.add_argument("--extras", action="store_true", help="enable optional fitness rules")
    p.add_argument("--seed", type=int, default=None, help="random seed for reproducible runs")
    p.add_argument("--tune", action="store_true",
                   help="halve the mutation rate while results keep improving")
    p.add_argument("--output", default="output", help="output directory")
    p.add_argument("--order", choices=("time", "activity"), default="time")
    p.add_argument("--show", type=int, default=None, help="print only the first N activities")
    p.add_argument("--every", type=int, default=1, help="print every Nth generation")
    p.add_argument("--no-plot", action="store_true", help="skip the terminal chart")
    args = p.parse_args(argv)
    if args.population < 250:
        p.error("population must be at least 250")
    return args


def config_from_args(args) -> GAConfig:
    return GAConfig(
        population_size=args.population, mutation_rate=args.mutation_rate,
        min_generations=args.min_gens, max_generations=args.max_gens,
        improvement_threshold=args.threshold, elite=args.elite,
        crossover=args.crossover, temperature=args.temperature,
        extras=args.extras, seed=args.seed,
    )


def main(argv=None):
    args = parse_args(argv)
    cfg = config_from_args(args)
    out = args.output
    os.makedirs(out, exist_ok=True)

    if args.tune:
        print("Mutation-rate tuning: halving the rate while final average fitness improves\n")
        print(f"{'Rate':>10}  {'Best':>8}  {'FinalAvg':>9}  {'Gens':>5}  {'Time(s)':>7}")
        t0 = [time.perf_counter()]

        def on_run(s):
            now = time.perf_counter()
            print(f"{s['mutation_rate']:10.6f}  {s['best']:8.3f}  {s['final_average']:9.3f}  "
                  f"{s['generations']:>5}  {now - t0[0]:7.1f}")
            t0[0] = now

        runs = tune_mutation_rate(cfg, on_run=on_run)
        with open(os.path.join(out, "mutation_tuning.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["mutation_rate", "best", "final_average", "generations"])
            for s in runs:
                w.writerow([s["mutation_rate"], f"{s['best']:.4f}",
                            f"{s['final_average']:.4f}", s["generations"]])
        chosen = max(runs, key=lambda s: s["final_average"])
        cfg.mutation_rate = chosen["mutation_rate"]
        result = chosen["result"]
        print(f"\nChosen mutation rate: {cfg.mutation_rate}\n")
        log = report.GenerationLog(os.path.join(out, "generation_log.txt"))
        for row in result.history:
            log(row)
        log.close()
        print(report.HEADER)
        for row in result.history:
            if row["generation"] % args.every == 0 or row is result.history[-1]:
                print(report.format_generation(row))
    else:
        log = report.GenerationLog(os.path.join(out, "generation_log.txt"))

        def on_generation(row):
            log(row)
            if row["generation"] == 1 or row["generation"] % args.every == 0:
                print(report.format_generation(row))

        print(report.HEADER)
        start = time.perf_counter()
        result = run(cfg, on_generation)
        log.close()
        last = result.history[-1]
        if last["generation"] % args.every:
            print(report.format_generation(last))
        print(f"\nFinished in {time.perf_counter() - start:.1f}s")

    last = result.history[-1]
    reason = ("average improvement below "
              f"{cfg.improvement_threshold}% after {cfg.min_generations}+ generations"
              if result.generations < cfg.max_generations else "max generations reached")
    print(f"Stopped after {result.generations} generations: {reason}.")
    print(f"Final generation  best={last['best']:.3f}  avg={last['average']:.3f}  "
          f"worst={last['worst']:.3f}")
    print(f"Best fitness found: {result.best_fitness:.3f}\n")

    title = "Best schedule" + (f" (first {args.show})" if args.show else "")
    print(f"{title}, ordered by {args.order}:")
    print(report.format_schedule(result.best_schedule, args.order, limit=args.show))
    print("\nFitness breakdown:")
    print(report.format_breakdown(result.best_schedule, cfg.extras))
    print("\nConstraint violations:")
    print(report.format_violations(result.best_schedule))

    report.write_schedule_file(os.path.join(out, "schedule.txt"), result, cfg)
    report.write_history_csv(os.path.join(out, "fitness_history.csv"), result.history)
    png = report.plot_png(os.path.join(out, "fitness_plot.png"), result.history)

    if not args.no_plot:
        print()
        report.plot_terminal(result.history)

    print(f"\nWrote {out}/schedule.txt, fitness_history.csv, generation_log.txt"
          + (", fitness_plot.png" if png else "")
          + (", mutation_tuning.csv" if args.tune else ""))
    return result


if __name__ == "__main__":
    main()
