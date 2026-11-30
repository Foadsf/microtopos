"""Typed check results for the self-test. One normalization, shared across CLI and JSON logs."""

from std.collections import List


@fieldwise_init
struct Status(Copyable, Equatable, ImplicitlyCopyable, Movable, Writable):
    var code: Int

    comptime PASS = Status(0)
    comptime FAIL = Status(1)
    comptime INFO = Status(2)
    comptime ERROR = Status(3)

    def as_str(self) -> String:
        if self.code == 0:
            return String("PASS")
        if self.code == 1:
            return String("FAIL")
        if self.code == 2:
            return String("info")
        return String("ERROR")

    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


def normalize(ok: Optional[Bool]) -> Status:
    """None -> INFO; True -> PASS; False -> FAIL."""
    if not ok:
        return Status.INFO
    return Status.PASS if ok.value() else Status.FAIL


@fieldwise_init
struct CheckResult(Copyable, Movable, Writable):
    var check: String
    var seed: Int
    var measured: String
    var threshold: String
    var status: Status

    def failed(self) -> Bool:
        return self.status == Status.FAIL or self.status == Status.ERROR


def from_row(
    name: StringSlice,
    seed: Int,
    measured: StringSlice,
    threshold: StringSlice,
    ok: Optional[Bool],
) -> CheckResult:
    return CheckResult(String(name), seed, String(measured), String(threshold), normalize(ok))


@fieldwise_init
struct Summary(Copyable, ImplicitlyCopyable, Movable, Writable):
    var passed: Int
    var failed: Int
    var info: Int
    var errors: Int

    def ok(self) -> Bool:
        """True only for a non-empty set with at least one pass and no failure or error."""
        return self.failed == 0 and self.errors == 0 and self.passed > 0


def summarize(results: List[CheckResult]) -> Summary:
    var p = 0
    var f = 0
    var info = 0
    var err = 0
    for i in range(len(results)):
        var st = results[i].status
        if st == Status.PASS:
            p += 1
        elif st == Status.FAIL:
            f += 1
        elif st == Status.INFO:
            info += 1
        else:
            err += 1
    return Summary(p, f, info, err)
