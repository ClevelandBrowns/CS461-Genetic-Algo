"""Fitness function for a schedule (Appendix A rubric).

A schedule is a sequence of N_ACTIVITIES genes; gene i is
(room_index, time_index, facilitator_index) for ACTIVITIES[i].

The fitness of a schedule is the sum of the per-activity scores plus the
activity-specific (SLA101/SLA191) adjustments. `score_breakdown` returns the
total split into named components, which makes the rubric easy to test and
to explain in the report.
"""

from collections import Counter
from itertools import product

from data import (
    ACTIVITIES, ROOMS, FACILITATORS, TIMES, TIME_PREFERENCES,
    N_ACTIVITIES, SLA101, SLA191, TYLER, ROOM, TIME, FAC, in_far_building,
)

# ----------------------------------------------------------------- constants
ROOM_CONFLICT = -0.5

ROOM_TOO_SMALL = -0.5
ROOM_OVER_3X = -0.4
ROOM_OVER_1_5X = -0.2
ROOM_GOOD = 0.3

FAC_PREFERRED = 0.5
FAC_OTHER = 0.2
FAC_UNLISTED = -0.1

FAC_ONE_IN_SLOT = 0.2
FAC_DOUBLE_BOOKED = -0.2
FAC_OVERLOAD = -0.5          # more than 4 activities total
FAC_UNDERLOAD = -0.4         # fewer than 3 activities total
FAC_MAX_LOAD = 4
FAC_MIN_LOAD = 3
TYLER_EXEMPT_BELOW = 2       # Tyler: no underload penalty if he has < 2

SECTIONS_FAR_APART = 0.5     # two sections > 4 hours apart
SECTIONS_SAME_SLOT = -0.5
SECTIONS_MIN_GAP = 4

CROSS_CONSECUTIVE = 0.5      # a 101 and a 191 section in consecutive slots
CROSS_FAR_BUILDING = -0.4    # ...and exactly one of them in Roman/Beach
CROSS_ONE_HOUR_GAP = 0.25    # separated by 1 hour (e.g. 10 AM & 12 PM)
CROSS_SAME_SLOT = -0.25


# ------------------------------------------------------------ lookup tables
def room_size_score(activity_index: int, room_index: int) -> float:
    """Required room-size rule."""
    enroll = ACTIVITIES[activity_index].enrollment
    cap = ROOMS[room_index].capacity
    if cap < enroll:
        return ROOM_TOO_SMALL
    if cap > 3 * enroll:
        return ROOM_OVER_3X
    if cap > 1.5 * enroll:
        return ROOM_OVER_1_5X
    return ROOM_GOOD


def scaled_room_size_score(activity_index: int, room_index: int) -> float:
    """Optional room-size rule based on used-space rate (replaces the required
    rule when extras are enabled)."""
    rate = ACTIVITIES[activity_index].enrollment / ROOMS[room_index].capacity
    if rate > 1.0:
        return -1.0   # too small
    if rate >= 0.83:
        return 0.8
    if rate >= 0.75:
        return 0.5
    if rate >= 0.67:
        return 0.2
    if rate >= 0.50:
        return -0.3
    return -0.6


def facilitator_score(activity_index: int, fac_index: int) -> float:
    act = ACTIVITIES[activity_index]
    name = FACILITATORS[fac_index]
    if name in act.preferred:
        return FAC_PREFERRED
    if name in act.other:
        return FAC_OTHER
    return FAC_UNLISTED


def equipment_score(activity_index: int, room_index: int) -> float:
    """Optional equipment rule: all requirements met +0.2, some met -0.1,
    none met -0.3. Activities with no requirements score 0."""
    need = ACTIVITIES[activity_index].equipment
    if not need:
        return 0.0
    met = len(need & ROOMS[room_index].equipment)
    if met == len(need):
        return 0.2
    if met > 0:
        return -0.1
    return -0.3


def time_preference_score(fac_index: int, time_index: int) -> float:
    prefs = TIME_PREFERENCES.get(FACILITATORS[fac_index], {})
    return prefs.get(TIMES[time_index], 0.0)


_A, _R, _F, _T = range(N_ACTIVITIES), range(len(ROOMS)), range(len(FACILITATORS)), range(len(TIMES))
ROOM_TABLE = [[room_size_score(a, r) for r in _R] for a in _A]
SCALED_ROOM_TABLE = [[scaled_room_size_score(a, r) for r in _R] for a in _A]
FAC_TABLE = [[facilitator_score(a, f) for f in _F] for a in _A]
EQUIP_TABLE = [[equipment_score(a, r) for r in _R] for a in _A]
TIME_PREF_TABLE = [[time_preference_score(f, t) for t in _T] for f in _F]

COMPONENTS = (
    "room_conflict", "room_size", "facilitator_pref", "facilitator_slot_load",
    "facilitator_total_load", "facilitator_consecutive", "sla_sections",
    "sla_101_191", "time_preference", "equipment",
)


# ------------------------------------------------------------------ scoring
def _genes(schedule):
    """Accept a numpy array or nested sequence; return a list of 3-tuples."""
    if hasattr(schedule, "tolist"):
        schedule = schedule.tolist()
    return [tuple(g) for g in schedule]


def _section_pair_score(genes, pair) -> float:
    t1, t2 = genes[pair[0]][TIME], genes[pair[1]][TIME]
    gap = abs(t1 - t2)
    if gap == 0:
        return SECTIONS_SAME_SLOT
    if gap > SECTIONS_MIN_GAP:
        return SECTIONS_FAR_APART
    return 0.0


def score_breakdown(schedule, extras: bool = False) -> dict:
    """Return the fitness of `schedule` split into named components."""
    genes = _genes(schedule)
    s = dict.fromkeys(COMPONENTS, 0.0)

    room_time = Counter((g[ROOM], g[TIME]) for g in genes)
    fac_time = Counter((g[FAC], g[TIME]) for g in genes)
    fac_total = Counter(g[FAC] for g in genes)
    room_table = SCALED_ROOM_TABLE if extras else ROOM_TABLE

    # ---- per-activity rules
    for a, (r, t, f) in enumerate(genes):
        if room_time[(r, t)] > 1:
            s["room_conflict"] += ROOM_CONFLICT
        s["room_size"] += room_table[a][r]
        s["facilitator_pref"] += FAC_TABLE[a][f]

        s["facilitator_slot_load"] += (
            FAC_ONE_IN_SLOT if fac_time[(f, t)] == 1 else FAC_DOUBLE_BOOKED)

        load = fac_total[f]
        if load > FAC_MAX_LOAD:
            s["facilitator_total_load"] += FAC_OVERLOAD
        elif load < FAC_MIN_LOAD:
            exempt = f == TYLER and load < TYLER_EXEMPT_BELOW
            if not exempt:
                s["facilitator_total_load"] += FAC_UNDERLOAD

        if extras:
            s["time_preference"] += TIME_PREF_TABLE[f][t]
            s["equipment"] += EQUIP_TABLE[a][r]

    # ---- a facilitator in consecutive slots: penalise if exactly one of the
    # two activities is in Roman/Beach (counted once per pair).
    for i in range(N_ACTIVITIES):
        for j in range(i + 1, N_ACTIVITIES):
            gi, gj = genes[i], genes[j]
            if gi[FAC] == gj[FAC] and abs(gi[TIME] - gj[TIME]) == 1:
                if in_far_building(gi[ROOM]) != in_far_building(gj[ROOM]):
                    s["facilitator_consecutive"] += CROSS_FAR_BUILDING

    # ---- activity-specific adjustments
    s["sla_sections"] += _section_pair_score(genes, SLA101)
    s["sla_sections"] += _section_pair_score(genes, SLA191)

    for a101, a191 in product(SLA101, SLA191):
        g1, g2 = genes[a101], genes[a191]
        gap = abs(g1[TIME] - g2[TIME])
        if gap == 1:
            s["sla_101_191"] += CROSS_CONSECUTIVE
            if in_far_building(g1[ROOM]) != in_far_building(g2[ROOM]):
                s["sla_101_191"] += CROSS_FAR_BUILDING
        elif gap == 2:
            s["sla_101_191"] += CROSS_ONE_HOUR_GAP
        elif gap == 0:
            s["sla_101_191"] += CROSS_SAME_SLOT

    return s


def evaluate(schedule, extras: bool = False) -> float:
    """Total fitness of one schedule."""
    return sum(score_breakdown(schedule, extras).values())


# --------------------------------------------------------------- violations
def violations(schedule) -> dict:
    """Constraint-violation counts for reporting."""
    genes = _genes(schedule)
    room_time = Counter((g[ROOM], g[TIME]) for g in genes)
    fac_time = Counter((g[FAC], g[TIME]) for g in genes)
    fac_total = Counter(g[FAC] for g in genes)

    v = {
        "room_conflicts": sum(c - 1 for c in room_time.values() if c > 1),
        "room_too_small": sum(
            1 for a, g in enumerate(genes)
            if ROOMS[g[ROOM]].capacity < ACTIVITIES[a].enrollment),
        "room_too_big": sum(
            1 for a, g in enumerate(genes)
            if ROOMS[g[ROOM]].capacity > 1.5 * ACTIVITIES[a].enrollment),
        "facilitator_double_booked": sum(c - 1 for c in fac_time.values() if c > 1),
        "facilitator_overloaded": sum(1 for c in fac_total.values() if c > FAC_MAX_LOAD),
        "facilitator_unlisted": sum(
            1 for a, g in enumerate(genes) if FAC_TABLE[a][g[FAC]] == FAC_UNLISTED),
        "sla_same_slot": 0,
        "tyler_underloaded": 0,
    }
    for pair in (SLA101, SLA191):
        if genes[pair[0]][TIME] == genes[pair[1]][TIME]:
            v["sla_same_slot"] += 1
    for a101, a191 in product(SLA101, SLA191):
        if genes[a101][TIME] == genes[a191][TIME]:
            v["sla_same_slot"] += 1
    tyler = fac_total.get(TYLER, 0)
    if TYLER_EXEMPT_BELOW <= tyler < FAC_MIN_LOAD:
        v["tyler_underloaded"] = 1
    return v
