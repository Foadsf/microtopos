"""Canonical unit identifiers. Code compares canonical IDs only; display labels are for people."""

comptime UM = "um"
comptime FRAMES = "frames"


def canon(unit: Optional[String]) raises -> String:
    """Canonical unit ID ('um' or 'frames'); raises on missing or unknown units (never guesses)."""
    if not unit:
        raise Error("missing unit")
    var s = String(unit.value().strip())
    if s == "um" or s == "µm" or s == "μm" or s == "micrometre" or s == "micrometer":
        return String(UM)
    if s == "frames" or s == "frame":
        return String(FRAMES)
    raise Error(String("unknown unit '", unit.value(), "'"))


def is_um(unit: Optional[String]) -> Bool:
    try:
        return canon(unit) == UM
    except:
        return False


def label(unit: Optional[String]) -> String:
    """Display label: 'µm' or 'frames'."""
    try:
        return String("µm") if canon(unit) == UM else String("frames")
    except:
        return unit.value() if unit else String("None")
