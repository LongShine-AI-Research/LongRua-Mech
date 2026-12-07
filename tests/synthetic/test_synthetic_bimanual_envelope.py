"""Swept pad clearances for a vertical handoff to a stationary receiver."""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
import pytest

from longmech.mechanisms.geometry import orient

# A cylindrical rod presents the same width to either closing axis. Its 40 mm length
# spans both grip bands when the giver finishes 10 mm below the receiver's fingers.
ROD_WIDTH_M = 0.004
ROD_LENGTH_M = 0.040
OPEN_GAP_M = 0.010
PAD_THICKNESS_M = 0.005
PAD_HALF_SPAN_M = 0.003
PAD_HALF_HEIGHT_M = 0.003


@dataclass(frozen=True)
class Box:
    lo: np.ndarray
    hi: np.ndarray

    def sweep_to(self, other):
        """Exact extrusion for a box translating along a single axis."""
        return Box(np.minimum(self.lo, other.lo), np.maximum(self.hi, other.hi))

    def clearance(self, other):
        gap = np.maximum(self.lo - other.hi, other.lo - self.hi)
        # Outside: Euclidean separation. Inside: signed minimum translation to clear.
        return float(np.linalg.norm(np.maximum(0.0, gap))) if max(gap) > 0 else float(max(gap))


def pads(gap, yaw_deg, z):
    _, yaw, _ = orient(yaw_deg, pitch=90.0)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    boxes = []
    for side in (-1, 1):
        x = (side * gap / 2, side * (gap / 2 + PAD_THICKNESS_M))
        y = (-PAD_HALF_SPAN_M, PAD_HALF_SPAN_M)
        points = np.array(list(product(x, y, (z - PAD_HALF_HEIGHT_M, z + PAD_HALF_HEIGHT_M))))
        points = points @ rotation.T
        boxes.append(Box(points.min(axis=0), points.max(axis=0)))
    return boxes


def swept_clearance(start, finish, fixed):
    sweep = [a.sweep_to(b) for a, b in zip(start, finish, strict=True)]
    return min(a.clearance(b) for a, b in product(sweep, fixed))


def grips_rod(pads_at_pose, rod_center_z):
    """Check axial overlap and tangency against the rod's circular cross section."""
    bottom, top = rod_center_z - ROD_LENGTH_M / 2, rod_center_z + ROD_LENGTH_M / 2
    for pad in pads_at_pose:
        dz = min(top, pad.hi[2]) - max(bottom, pad.lo[2])
        radial = np.linalg.norm(np.maximum(0.0, np.maximum(pad.lo[:2], -pad.hi[:2])))
        if dz <= 0 or not math.isclose(radial, ROD_WIDTH_M / 2, abs_tol=1e-12):
            return False
    return True


@pytest.mark.parametrize(("receiver_yaw", "expected_mm"), [
    (90, 2.0), (-90, 2.0), (0, -2.0), (180, -2.0),
])
def test_receiver_clearance_and_continuous_rod_retention(receiver_yaw, expected_mm):
    start_z, end_z = 0.025, -0.010
    giver_start = pads(ROD_WIDTH_M, 0.0, start_z)
    giver_finish = pads(ROD_WIDTH_M, 0.0, end_z)
    receiver_open = pads(OPEN_GAP_M, receiver_yaw, 0.0)

    descent_m = swept_clearance(giver_start, giver_finish, receiver_open)
    assert descent_m * 1000 == pytest.approx(expected_mm)
    assert grips_rod(giver_start, start_z)
    if descent_m < 0:
        # Refuse to start a colliding handoff. The giver still has the rod.
        assert not grips_rod(receiver_open, start_z)
        print(f"Yaw {receiver_yaw:+d}°: {descent_m * 1000:+.1f} mm, giver retains on refusal")
        return

    receiver_closed = pads(ROD_WIDTH_M, receiver_yaw, 0.0)
    giver_open = pads(OPEN_GAP_M, 0.0, end_z)
    assert grips_rod(giver_finish, end_z)
    closing_m = swept_clearance(receiver_open, receiver_closed, giver_finish)
    assert closing_m * 1000 == pytest.approx(4.0)
    assert grips_rod(receiver_closed, end_z)
    opening_m = swept_clearance(giver_finish, giver_open, receiver_closed)
    assert opening_m * 1000 == pytest.approx(4.0)
    assert not grips_rod(giver_open, end_z)
    withdraw_m = swept_clearance(giver_open, pads(OPEN_GAP_M, 0.0, start_z), receiver_closed)
    assert withdraw_m * 1000 == pytest.approx(2.0)
    assert grips_rod(receiver_closed, end_z)
    print(f"Yaw {receiver_yaw:+d}°: {descent_m * 1000:+.1f} mm, receiver retains after withdrawal")
