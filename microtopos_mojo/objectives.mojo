"""User objective set validation, presets, and single-entry-point optics resolution."""

from std.collections import Dict, List
from std.math import isfinite
from .optics import MAG_MAX, MAG_MIN, N_MAX, N_MIN, Objective, builtin_objectives, leitz_npl_objectives

comptime SCHEMA: Int = 1
comptime MAX_OBJECTIVES: Int = 20
comptime KEYED: Int = 9
comptime DEFAULT_PRESET = "Generic (4x, 10x, 40x, 100x oil)"
comptime LEITZ_NPL_PRESET = "Leitz NPL (5x, 10x, 20x, 50x Fluotar)"


def problems(objs: List[Objective]) -> List[String]:
    """Returns every validation problem as a sentence; empty when valid."""
    var out = List[String]()
    if len(objs) == 0:
        out.append(String("The set needs at least one objective."))
    if len(objs) > MAX_OBJECTIVES:
        out.append(String("At most 20 objectives are supported."))
    var seen = Dict[String, String]()
    for k in range(len(objs)):
        var o = objs[k].copy()
        var stripped = String(o.name.strip())
        if stripped.byte_length() == 0:
            out.append(String("Objective ", k + 1, ": the name is empty."))
        elif stripped != o.name:
            out.append(String("Objective ", k + 1, ": the name starts or ends with a space."))
        elif len(stripped.codepoints()) > 60:
            out.append(String("Objective ", k + 1, ": the name is longer than 60 characters."))
        elif "|" in stripped:
            out.append(String("Objective ", k + 1, ": the name may not contain '|'."))
        else:
            var lower = stripped.lower()
            if lower in seen:
                out.append(String("Objective ", k + 1, ": duplicate name '", stripped, "'."))
            else:
                seen[lower] = stripped
        if not (isfinite(o.magnification) and isfinite(o.na) and isfinite(o.immersion_n)):
            out.append(String("Objective ", k + 1, ": non-finite optical parameter."))
        else:
            if o.magnification < MAG_MIN or o.magnification > MAG_MAX:
                out.append(String("Objective ", k + 1, ": magnification out of range 0.5-250."))
            if o.immersion_n < N_MIN or o.immersion_n > N_MAX:
                out.append(String("Objective ", k + 1, ": immersion index n out of range 1.0-1.8."))
            if o.na <= 0.0:
                out.append(String("Objective ", k + 1, ": NA must be greater than 0."))
            elif o.na > o.immersion_n:
                out.append(String("Objective ", k + 1, ": NA exceeds immersion index n."))
        if len(o.cover.codepoints()) > 12:
            out.append(String("Objective ", k + 1, ": cover-glass note is longer than 12 characters."))
    return out^


def validate(objs: List[Objective]) raises:
    var p = problems(objs)
    if len(p) > 0:
        var msg = String("")
        for i in range(len(p)):
            if i > 0:
                msg += " "
            msg += p[i]
        raise Error(msg)


struct ObjectiveSet(Copyable, Movable):
    var objectives: List[Objective]
    var source: String
    var date: String
    var revision: Int

    def __init__(
        out self,
        var objectives: List[Objective],
        source: StringSlice = DEFAULT_PRESET,
        date: StringSlice = "",
        revision: Int = 0,
    ) raises:
        validate(objectives)
        self.objectives = objectives^
        self.source = String(source)
        self.date = String(date)
        self.revision = revision

    @staticmethod
    def default_set() raises -> ObjectiveSet:
        return ObjectiveSet(builtin_objectives(), DEFAULT_PRESET)

    @staticmethod
    def preset(name: StringSlice) raises -> ObjectiveSet:
        if name == DEFAULT_PRESET:
            return ObjectiveSet(builtin_objectives(), DEFAULT_PRESET)
        if name == LEITZ_NPL_PRESET:
            return ObjectiveSet(leitz_npl_objectives(), LEITZ_NPL_PRESET)
        raise Error(String("unknown preset '", name, "'"))

    def get(self, name: StringSlice) -> Optional[Objective]:
        for i in range(len(self.objectives)):
            if self.objectives[i].name == name:
                return self.objectives[i].copy()
        return None


def resolve(
    name: Optional[String],
    recorded_spec: Optional[Objective],
    objset: ObjectiveSet,
) raises -> Objective:
    """Resolve objective optics: recorded spec -> active set -> built-in presets (never guesses)."""
    if recorded_spec:
        var s = recorded_spec.value().copy()
        var single = List[Objective]()
        single.append(s.copy())
        if len(problems(single)) == 0:
            return s^
    if not name or name.value().byte_length() == 0:
        raise Error("result or session does not name the objective it was made with")
    var target = name.value()
    var found = objset.get(target)
    if found:
        return found.value().copy()
    var defaults = builtin_objectives()
    for i in range(len(defaults)):
        if defaults[i].name == target:
            return defaults[i].copy()
    var leitz = leitz_npl_objectives()
    for i in range(len(leitz)):
        if leitz[i].name == target:
            return leitz[i].copy()
    raise Error(String("objective '", target, "' is not in the objective list and has no recorded optics"))
