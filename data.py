"""Problem data for the SLA activity scheduling problem (Appendix A)."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Activity:
    name: str
    enrollment: int
    preferred: tuple
    other: tuple
    equipment: frozenset = field(default_factory=frozenset)  # optional rule


@dataclass(frozen=True)
class Room:
    name: str
    capacity: int
    equipment: frozenset = field(default_factory=frozenset)  # optional rule

    @property
    def building(self) -> str:
        return self.name.split()[0]


FACILITATORS = (
    "Lock", "Glen", "Banks", "Richards", "Shaw",
    "Singer", "Uther", "Tyler", "Numen", "Zeldin",
)

TIMES = ("10 AM", "11 AM", "12 PM", "1 PM", "2 PM", "3 PM")
# Hour-of-day for each slot index; slots are one hour apart, so index
# differences equal hour differences.
TIME_HOURS = (10, 11, 12, 13, 14, 15)

LAB = "Lab"
PROJ = "Projector"

_SLA1XX_PREF = ("Glen", "Lock", "Banks")
_SLA1XX_OTHER = ("Numen", "Richards", "Shaw", "Singer")
_SLA2XX_PREF = ("Glen", "Banks", "Zeldin", "Lock", "Singer")
_SLA2XX_OTHER = ("Richards", "Uther", "Shaw")

ACTIVITIES = (
    Activity("SLA101A", 40, _SLA1XX_PREF, _SLA1XX_OTHER),
    Activity("SLA101B", 35, _SLA1XX_PREF, _SLA1XX_OTHER),
    Activity("SLA191A", 45, _SLA1XX_PREF, _SLA1XX_OTHER, frozenset({LAB})),
    Activity("SLA191B", 40, _SLA1XX_PREF, _SLA1XX_OTHER, frozenset({LAB})),
    Activity("SLA201", 60, _SLA2XX_PREF, _SLA2XX_OTHER),
    Activity("SLA291", 50, _SLA2XX_PREF, _SLA2XX_OTHER, frozenset({LAB})),
    Activity("SLA303", 25, ("Glen", "Zeldin"), ("Banks",), frozenset({LAB, PROJ})),
    Activity("SLA304", 20, ("Singer", "Uther"), ("Richards",), frozenset({LAB})),
    Activity("SLA394", 15, ("Tyler", "Singer"), ("Richards", "Zeldin")),
    # Appendix A lists Zeldin as both preferred and other for SLA449;
    # preferred is checked first, so Zeldin scores as preferred.
    Activity("SLA449", 30, ("Tyler", "Zeldin", "Uther"), ("Zeldin", "Shaw"), frozenset({PROJ})),
    Activity("SLA451", 90, ("Lock", "Banks", "Zeldin"),
             ("Tyler", "Singer", "Shaw", "Glen"), frozenset({LAB, PROJ})),
)

ROOMS = (
    Room("Beach 201", 18, frozenset({PROJ})),
    Room("Beach 301", 25, frozenset({LAB, PROJ})),
    Room("Frank 119", 95, frozenset({LAB, PROJ})),
    Room("Loft 206", 55),
    Room("Loft 310", 48, frozenset({LAB})),
    Room("James 325", 110, frozenset({LAB, PROJ})),
    Room("Roman 201", 40),
    Room("Roman 216", 80, frozenset({LAB, PROJ})),
    Room("Slater 003", 32, frozenset({LAB, PROJ})),
)

N_ACTIVITIES = len(ACTIVITIES)
N_ROOMS = len(ROOMS)
N_TIMES = len(TIMES)
N_FACILITATORS = len(FACILITATORS)

# Gene layout: schedule[i] = (room_index, time_index, facilitator_index)
ROOM, TIME, FAC = 0, 1, 2
DOMAIN_SIZES = (N_ROOMS, N_TIMES, N_FACILITATORS)

ACTIVITY_INDEX = {a.name: i for i, a in enumerate(ACTIVITIES)}
FACILITATOR_INDEX = {f: i for i, f in enumerate(FACILITATORS)}
ROOM_INDEX = {r.name: i for i, r in enumerate(ROOMS)}
TIME_INDEX = {t: i for i, t in enumerate(TIMES)}

SLA101 = (ACTIVITY_INDEX["SLA101A"], ACTIVITY_INDEX["SLA101B"])
SLA191 = (ACTIVITY_INDEX["SLA191A"], ACTIVITY_INDEX["SLA191B"])
TYLER = FACILITATOR_INDEX["Tyler"]

# Buildings considered "far" for consecutive-slot rules.
FAR_BUILDINGS = ("Roman", "Beach")


def in_far_building(room_index: int) -> bool:
    return ROOMS[room_index].building in FAR_BUILDINGS


# Optional time-slot preferences: facilitator -> {time label: score}
TIME_PREFERENCES = {
    "Glen": {"10 AM": 0.1, "11 AM": 0.1, "3 PM": -0.2},
    "Banks": {"10 AM": 0.1, "12 PM": 0.1, "11 AM": -0.1, "1 PM": -0.1},
    "Tyler": {"2 PM": 0.1, "3 PM": 0.1, "10 AM": -0.2, "11 AM": -0.2},
    "Singer": {"12 PM": -0.3},
}
