# LLM Usage Disclosure

## Tool and model

| | |
|---|---|
| Assistant | Claude Code (Claude desktop app, Code tab) |
| Model | Claude Opus 5.5 (`claude-opus-5-5`), by Anthropic |
| Date | 2026-12-06 |

## Prompts (in order)

1. Attached the assignment document (`CS461Program2-2.docx`) and asked for a
   summary of how Claude would program a solution and what the output should
   look like, before any code was written.
2. Asked for an explanation of how the genetic algorithm would work, and
   whether it is essentially a "best combination generator/selector".
3. Asked Claude to check whether Python was installed, which version, and what
   else needed to be installed.
4. Asked Claude to start working on the assignment, provide a test suite in a
   separate file to verify the output, and create the project as a git repo
   at `C:\code\CS461-Genetic-Algorithm`.
5. Asked for this LLM usage file, with a spot at the top for the chat link.

## What Claude did

**Planning and explanation (prompts 1–2)**
- Read the assignment and proposed a design: Python with NumPy, a schedule
  represented as (room, time, facilitator) per activity, softmax selection,
  crossover, mutation, and the required stopping rule and outputs.
- Pointed out ambiguities in the assignment (e.g. "7 rooms" while 9 are
  listed, Zeldin listed twice for SLA449, the Dr. Tyler exception wording,
  the facilitator consecutive-slot rule).
- Explained the GA conceptually: why brute force is infeasible (~10³⁰
  schedules), and how selection, crossover, mutation and the mutation rate
  work together over generations.

**Environment (prompt 3)**
- Checked the machine: Python 3.13.7 and pip were already installed;
  NumPy, plotext and matplotlib were missing.

**Implementation (prompt 4)**
- Created the folder, ran `git init`, and installed NumPy, plotext and
  matplotlib. plotext 6.x had an incompatible API, so Claude installed 5.3.2
  and pinned `plotext<6` in `requirements.txt`.
- Wrote the code:
  - `data.py` – Appendix A data (activities, rooms, times, facilitators,
    optional equipment and time preferences).
  - `fitness.py` – the fitness rubric, split into named components, plus
    constraint-violation counts and the optional rules.
  - `ga.py` – population (PCG64DXSM RNG), softmax selection, uniform /
    single-point crossover, mutation, elitism, stopping rule (≥ 100
    generations and < 1 % average improvement), mutation-rate halving.
  - `report.py` – per-generation metrics, schedule printing (by time /
    activity / building / facilitator), CSV history, timestamped log,
    terminal chart (plotext) and PNG chart (matplotlib).
  - `main.py` – command-line interface.
  - `README.md`, `requirements.txt`, `.gitignore`.
- Wrote `test_ga.py` (55 unittest tests): data checks, each fitness rule
  against hand-computed values, GA operators, stopping rule,
  reproducibility, and an end-to-end run that checks the output files.
- Ran the tests (all pass) and ran the program: the default run reached a
  best fitness of 11.2 with no constraint violations; the mutation-rate
  tuning run chose a rate of 0.00125.
- Claude fixed its own mistakes found while testing (two test setups that
  collided with existing assignments, and the plotext version issue).

**Documentation (prompt 5)**
- Wrote this file.

## Interpretation decisions made by Claude

These are documented in `README.md` and were not specified by the assignment:
- All 9 listed rooms are used.
- Zeldin scores as preferred for SLA449.
- Dr. Tyler's under-load penalty is waived only when he has fewer than 2
  activities (literal reading).
- The facilitator consecutive-slot rule applies the Roman/Beach building
  penalty (-0.4) once per pair.
- 2 elite schedules are carried over each generation; each parent pair
  produces two children.
