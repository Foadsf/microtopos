"""Mosaic views that share only a small part: a wide search over all shifts (registration.overlap_shift), then the
ordinary match on the common part (Mosaic._match_wide, _match_part).

Phase correlation of whole views cannot report a shift beyond half a frame. Before, a shove of 60 % of the view lost
the track until the stage went back, and rows of a raster scan with less than half a view in common were never tied to
one another. Ground truth is the simulator's stage position (or a known crop of a synthetic world)."""

import math

import cv2
import numpy as np
import pytest
from _gen import OBJECTIVES, Cond, H, W, fresh, luma, make_pair

from microtopos.mosaic import Mosaic
from microtopos.registration import overlap_shift


def _wide(a, b, m=None):
    m = m or Mosaic()
    return m._match_wide(a, m._bp(a), b, m._bp(b))


def _at(s, x, y, **kw):
    """The simulator's frame with the stage at (x, y) preview px."""
    s.stage_x_um, s.stage_y_um = x * s.um_per_px, y * s.um_per_px
    return luma(s, noise=True, **kw)


@pytest.mark.parametrize("shift", [(200, 7), (-230, 31), (12, 170), (-150, -120)])
def test_overlap_shift_finds_the_common_part(shift):
    """Crops of one random world: the integer shift is exact, also beyond half a frame and along both axes."""
    world = np.random.default_rng(1).normal(0, 1, (900, 900)).astype(np.float32)
    dx, dy = shift
    a, b = world[300:540, 300:620], world[300 - dy:540 - dy, 300 - dx:620 - dx]
    got = overlap_shift(a, b)
    assert got[:2] == shift
    assert got[2] > 5.0


def test_a_faint_match_wins_over_chance_in_a_small_common_part():
    """Noise of twice the texture's strength: the true shift correlates at about 0.2 over 37 % of the frame, and somewhere
    a strip at the edge correlates higher by chance. Counting the shared pixels finds the true one in every world."""
    for seed in range(6):
        r = np.random.default_rng(seed)

        def texture(shape, r=r):
            t = cv2.GaussianBlur(r.normal(0, 1, shape).astype(np.float32), (0, 0), 1.5)
            return t / t.std()

        world = texture((900, 900))
        a, b = world[300:540, 300:620] + 2.5 * texture((240, 320)), world[293:533, 100:420] + 2.5 * texture((240, 320))
        dx, dy, _ = overlap_shift(a, b)
        assert math.hypot(dx - 200, dy - 7) < 3, seed


def test_a_repeating_layout_is_not_matched_at_the_wrong_repeat():
    """An array of equal chips 300 px apart: a view moved by 210 px looks exactly like one moved by -90 px, and the common
    part of either is too narrow to show the repeat."""
    r = np.random.default_rng(4)
    world = cv2.GaussianBlur(np.tile(r.uniform(0, 255, (400, 300)).astype(np.float32), (1, 5)), (0, 0), 1.2)
    a, b = world[50:50 + H, 400:400 + W], world[50:50 + H, 610:610 + W]
    assert _wide(a, b)[2] == 0.0


@pytest.mark.parametrize("name", OBJECTIVES)
@pytest.mark.parametrize("share", [0.5, 0.35, 0.25, 0.15])
def test_views_sharing_a_part_are_matched(name, share):
    """Measured on 12 pairs per share: all found; largest error 0.04 px at half a view, 0.35 px at 15 %."""
    for seed in (41, 42, 43):
        a, b, (tx, ty) = make_pair(seed, name, 0, Cond(f"share {share}", fixed=((1 - share) * W, 3.0)))
        dx, dy, q = _wide(a, b)
        assert q >= Mosaic.LOOP_NCC
        assert math.hypot(dx - tx, dy - ty) < 0.6


NOTHING_IN_COMMON = {
    "far": Cond("no overlap", far=(2.0 * W, 0.0)),
    "other specimen": Cond("other specimen", other_specimen=True),
    "flat patch": Cond("flat patch", far=(2.0 * W, 0.0), textureless=True),
    "grating": Cond("grating", grating=True),
}


@pytest.mark.parametrize("case", NOTHING_IN_COMMON)
def test_views_without_a_unique_common_part_are_refused(case):
    """Unrelated views, and a pattern that repeats: no single place stands out (separation at most 1.2 on 36 pairs, 2.7
    or more for true ones)."""
    for name in OBJECTIVES:
        for seed in (41, 42, 43):
            for draw in (0, 1):
                a, b, _ = make_pair(seed, name, draw, NOTHING_IN_COMMON[case])
                assert _wide(a, b)[2] < Mosaic.WEAK_NCC


@pytest.mark.parametrize("theta", [2.0, -3.0])
@pytest.mark.parametrize("share", [0.45, 0.3])
def test_shift_and_angle_of_a_turned_view(theta, share):
    """A view turned about its own centre: the shift is that of the view centre, not that of the common part's centre,
    which lies up to 7 px away from it here."""
    r = np.random.default_rng(0)
    world = cv2.GaussianBlur(r.uniform(0, 255, (900, 1300)).astype(np.float32), (0, 0), 2.0)
    world = (world - world.min()) / np.ptp(world) * 200 + 20

    def view(cx, cy, deg):
        M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
        M[:, 2] += ((W - 1) / 2 - cx, (H - 1) / 2 - cy)
        return cv2.warpAffine(world, M, (W, H), flags=cv2.INTER_CUBIC)

    m = Mosaic()
    m.track_rotation = True
    sx = (1 - share) * W
    dx, dy, q = _wide(view(500, 450, 0.0), view(500 + sx, 465, theta), m)
    assert q >= Mosaic.LOOP_NCC
    assert math.hypot(dx + sx, dy + 15) < 0.5
    assert m._last_rot == pytest.approx(theta, abs=0.15)


@pytest.mark.parametrize("share", [0.4, 0.2])
def test_a_shove_of_most_of_a_view_does_not_lose_the_track(share):
    for seed, name in ((41, OBJECTIVES[0]), (42, OBJECTIVES[1])):
        s = fresh(seed, name, (seed, name, "shove"), False, 3.5)
        m = Mosaic()
        for x in range(0, 61, 20):
            m.track(_at(s, x, 0))
        x = 60 + (1 - share) * W
        m.track(_at(s, x, 8))
        assert not m.lost and m.areas == 1
        assert math.hypot(m.x - x, m.y - 8) < 0.7


def test_a_lost_view_is_found_from_a_keyframe_that_shares_a_quarter_of_it():
    """The stage leaves the map and comes back beside a keyframe other than the last one: the last good frame does not
    help there, the keyframes do."""
    s = fresh(42, OBJECTIVES[0], "return", False, 4.0)
    m = Mosaic()
    for x in range(0, 401, 40):
        m.track(_at(s, x, 0))
    for _ in range(4):
        m.track(_at(s, 400, 900))
    assert m.lost
    y = 0.75 * H
    for _ in range(3):
        m.track(_at(s, 0, y))
    assert not m.lost and m.areas == 1
    assert math.hypot(m.x, m.y - y) < 0.7


def test_an_area_joins_the_map_from_a_strip_beside_it():
    """A second area is panned along the first with 30 % of the view in common all the way: it never shares half."""
    s = fresh(43, OBJECTIVES[0], "beside", False, 5.0)
    m = Mosaic()
    for x in range(0, 401, 40):
        m.track(_at(s, x, 0))
    for _ in range(46):
        m.track(_at(s, 900, 900))
    assert m.areas == 2
    y = 0.7 * H
    for k in range(1, 26):  # in steps the tracker follows, from outside to beside the first area
        m.track(_at(s, 900 - 20 * k, 900 - (900 - y) * k / 25))
    for x in range(400, 199, -20):
        m.track(_at(s, x, y))
    assert m.areas == 1
    assert math.hypot(m.x - 200, m.y - y) < 1.5


def test_neighbouring_rows_repair_a_bad_step_of_the_scan():
    """Four rows of 1600 px, 0.8 of a view height apart. One match in the second row reports 6 px in x and 3 px in y too
    much, so that keyframe and everything after it are misplaced by 6.7 px, and every later match agrees with them. The
    rows on both sides show it: the links to them put it back. RMS mismatch of neighbouring views in six such worlds:
    0.30 to 0.56 px; with the chain of keyframes alone 3.9 to 4.0 px; with links that weigh the same whether they rest on
    half a view or an eighth 0.6 to 1.0 px."""
    r = np.random.default_rng(0)
    world = cv2.GaussianBlur(r.normal(0, 1, (1000, 2100)).astype(np.float32), (0, 0), 2.5)
    world = 128 + world / world.std() * 18
    gap = round(0.8 * H)
    path = []
    for k in range(4):
        xs = np.arange(0, 1601, 40)[:: 1 if k % 2 == 0 else -1]
        path += [(x, k * gap) for x in xs]
        if k < 3:
            path += [(xs[-1], k * gap + d) for d in range(40, gap, 40)]
    m, stage = Mosaic(), []

    def bad_match(*args, **kwargs):
        dx, dy, q = Mosaic._match(m, *args, **kwargs)
        return dx - 6.0, dy - 3.0, q

    bad_from = path.index((800, gap))
    broken = False
    for n, (x, y) in enumerate(path):
        f = world[100 + y:100 + y + H, 100 + x:100 + x + W] + r.normal(0, 14, (H, W))
        if n == bad_from:
            m._match = bad_match
            broken = True
        if m.track(np.clip(f, 0, 255).astype(np.float32))[0]:
            stage.append((x, y))
            if broken:  # one keyframe was placed by the bad match: from here on the matcher is right again
                del m._match
                broken = False
    stage = np.array(stage)
    err = np.array([(k.x, k.y) for k in m.keyframes]) - stage
    mismatch = [math.hypot(*(err[i] - err[j])) for i in range(len(err)) for j in range(i)
                if stage[i][1] - stage[j][1] == gap and abs(stage[i][0] - stage[j][0]) < 0.7 * W]
    assert len(mismatch) > 30
    assert np.sqrt(np.mean(np.square(mismatch))) < 0.6
