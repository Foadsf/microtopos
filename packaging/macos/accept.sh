#!/bin/bash
# Accept a Linux-built macOS zip on a real Mac. Builds nothing; Apple's own tools and the program itself are the judges.
#
#   bash packaging/macos/accept.sh release/microtopos-VERSION-macos-ARCH.zip EVIDENCE_DIR
#
# Adapted from https://github.com/Foadsf/floss-macos-gui-mwe (tests/acceptance_macos.sh, MIT).
set -uo pipefail
mkdir -p "$2"
OUT=$(cd "$2" && pwd)
exec > >(tee "$OUT/acceptance.log") 2>&1

fail=0
check() {  # title, command...
    local title=$1; shift
    if "$@"; then echo "  [ok]   $title"; else echo "  [FAIL] $title"; fail=$((fail + 1)); fi
}
# no tool may hang the job (macOS has no `timeout`)
limit() { local seconds=$1; shift; perl -e 'alarm shift; exec @ARGV' "$seconds" "$@"; }

echo "== this Mac"; sw_vers; uname -m
WORK=$(mktemp -d)
ditto -x -k "$1" "$WORK" || exit 1
APP=$WORK/microtopos.app
EXE=$APP/Contents/MacOS/microtopos

echo "== signature"
check "codesign accepts the bundle" codesign --verify --deep --strict --verbose=2 "$APP"
codesign -dv "$APP"
unsigned=0
while IFS= read -r -d '' f; do
    codesign --verify --strict "$f" || unsigned=$((unsigned + 1))
done < <(find "$APP" -type f \( -name '*.so' -o -name '*.dylib' \) -print0)
check "codesign accepts every library in it" test "$unsigned" = 0

echo "== the program tests itself (from another folder, as a user would start it)"
cd "$WORK" || exit 1
QT_QPA_PLATFORM=offscreen check "--version" limit 120 "$EXE" --version
QT_QPA_PLATFORM=offscreen check "--selftest --quick --gui" \
    limit 1200 "$EXE" --selftest --quick --gui --json "$OUT/selftest.json"
check "it carries the serial library" jq -e '.pyserial != null' "$OUT/selftest.json"

echo "== opened like a user does, with the real window system"
check "open" open -n "$APP" --args --simulator
sleep 25
check "still running after 25 s" pgrep -f "$EXE"
limit 20 screencapture -x "$OUT/screen.png" || echo "  [note] no screenshot on this machine"
pkill -f "$EXE"; sleep 3
check "the signature still holds after use" codesign --verify --deep --strict "$APP"

echo
if [ "$fail" = 0 ]; then echo "ACCEPTANCE PASSED"; else echo "ACCEPTANCE FAILED: $fail check(s)"; fi
exit "$fail"
