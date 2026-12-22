"""A flat-slab plant with a clearance-limited jaw mount and pitched contact pads."""

import math

import pytest

from longmech.evidence import Calibration, EpisodeMemory, Sighting
from longmech.mechanisms.geometry import grasp_pose
from longmech.mechanisms.spine import acquire, pick_and_place

CAL = Calibration(table_z=0.75, arm_x={"right": 0.2})
CENTER = (0.17, 0.04)
SLAB_LENGTH = 0.075
SLAB_WIDTH = 0.032
MOUNT_CLEARANCE_M = 0.015
PAD_HALF_LENGTH_M = 0.021


class SlabPlant:
    KEEP, CLOSE, OPEN = 0, 1, -1

    def __init__(self, thickness_m, action_budget, *, move_cost=1, grip_cost=1):
        self.thickness = thickness_m
        self.step = 0
        self.limit = action_budget
        self.grasp_probe_action_bounds = (move_cost, grip_cost)
        self.moves = []
        self.closes = []
        self.xyz = (*CENTER, CAL.table_z + 0.10)
        self.pitch = 90.0
        self.holding = False
        self.is_open = True
        self.opened_count = 0
        self.center = CENTER

    def locate(self, prompt, *, camera, min_score):
        # The coarse depth observation resolves thin heights on an 8 mm floor. Tests
        # evaluate finger contact against the actual slab, not this coarse sighting.
        top = CAL.table_z + max(self.thickness, 0.008)
        return Sighting(
            True, (*self.center, CAL.table_z + self.thickness / 2), 0.0,
            SLAB_WIDTH, SLAB_LENGTH, top, {"views": 3},
        )

    def move_to(self, xyz, *, arm, pitch, yaw, path, gripper=None):
        assert arm == "right" and yaw == 0.0
        x, y, z = xyz
        actual_z = max(z, CAL.table_z + MOUNT_CLEARANCE_M)
        self.moves.append((tuple(xyz), pitch, path))
        self.step += self.grasp_probe_action_bounds[0]
        self.xyz = x, y, actual_z
        self.pitch = pitch
        # The pad runs along the slab length, perpendicular to the closing axis. A pitched
        # pad's low corner overlaps the side only if the slab extends over its projection.
        corner_z = actual_z - PAD_HALF_LENGTH_M * math.cos(math.radians(pitch))
        assert corner_z >= CAL.table_z, "the pad went through the support plane"
        if self.holding:
            self.center = (x, y)
        return {
            "reached": abs(actual_z - z) <= 0.01, "path": path, "final_xyz": self.xyz,
            "dist_to_target_m": abs(actual_z - z), "steps_used": self.grasp_probe_action_bounds[0],
        }

    def set_gripper(self, arm, cmd):
        assert arm == "right"
        self.step += self.grasp_probe_action_bounds[1]
        if cmd == self.OPEN:
            self.holding, self.is_open = False, True
            self.opened_count += 1
            return {"holding": None, "max_actions": self.limit}
        assert cmd == self.CLOSE and self.is_open
        self.is_open = False
        pitch = math.radians(self.pitch)
        corner_x = self.xyz[0] - PAD_HALF_LENGTH_M * math.sin(pitch)
        corner_z = self.xyz[2] - PAD_HALF_LENGTH_M * math.cos(pitch)
        self.holding = (
            abs(corner_x - self.center[0]) < SLAB_LENGTH / 2
            and abs(self.xyz[1] - self.center[1]) < SLAB_WIDTH / 2
            and CAL.table_z <= corner_z <= CAL.table_z + self.thickness
        )
        width = SLAB_WIDTH if self.holding else 0.0
        self.closes.append((self.holding, width))
        return {"holding": self.holding, "width_m": width, "max_actions": self.limit}

    def state(self):
        opening = (SLAB_WIDTH - 0.0023) / 0.1091 if self.holding else float(self.is_open)
        return {"step": self.step, "right_opening": opening}

    def ended(self):
        return self.step >= self.limit


def test_thin_slabs_recover_without_spending_the_release_reserve():
    min_budget = 12
    recovered = []
    for thickness_mm in range(4, 15):
        slab = SlabPlant(thickness_mm / 1000, min_budget + 12)
        bare = SlabPlant(slab.thickness, slab.limit)
        det = bare.locate("flat slab", camera="cam_head", min_score=0.2)
        close_xyz = grasp_pose(det, CAL, depth_fraction=0.5)
        bare.move_to(close_xyz, arm="right", pitch=90.0, yaw=0.0, path="line")
        empty = bare.set_gripper("right", bare.CLOSE)
        assert (empty["holding"], empty["width_m"]) == (False, 0.0)

        memory = EpisodeMemory()
        verdict, state = acquire(slab, ["flat slab"], CAL, memory=memory, min_budget=min_budget)
        assert verdict.held and slab.holding, (thickness_mm, verdict)
        assert slab.closes[0] == (False, 0.0)
        probes = [entry for entry in memory.rollouts if entry.action == "probe_close"]
        assert 1 <= len(probes) == len(slab.closes) - 1 <= 3
        assert probes[-1].verdict.held and state["width_m"] == SLAB_WIDTH
        assert state["pitch"] < 90.0
        assert all(xyz[2] >= CAL.table_z + 0.0155 for xyz, _, _ in slab.moves[2:])
        assert slab.limit - slab.step >= min_budget
        recovered.append(len(probes))
    print(f"Thin slabs: {len(recovered)}/11 recovered vs 0/11 top-down, "
          f"max {max(recovered)} probes")


@pytest.mark.parametrize(("remaining", "move_cost", "grip_cost", "retry_closes"), [
    (20, 1, 1, 0),  # Exactly 8 surplus actions. Recovery needs strictly more.
    (24, 3, 4, 0),  # More than 8 surplus, but insufficient worst-case cost for a probe + lift.
    (26, 3, 4, 1),  # The first search fits. A second would consume the reserve.
])
def test_probe_budget_uses_the_device_action_bounds(remaining, move_cost, grip_cost, retry_closes):
    initial_cost = 2 * move_cost + grip_cost
    slab = SlabPlant(0.004, initial_cost + remaining, move_cost=move_cost, grip_cost=grip_cost)
    verdict, _ = acquire(slab, ["flat slab"], CAL)
    assert not verdict.held
    assert len(slab.closes) == retry_closes + 1
    assert slab.limit - slab.step >= 12


def test_pick_and_place_passes_its_reserve_to_acquire():
    slab = SlabPlant(0.008, 30)
    result = pick_and_place(slab, ["flat slab"], (0.1, 0.08), CAL, min_budget=20)
    assert not result.placed and slab.closes == [(False, 0.0)]
    assert slab.limit - slab.step == 27


def test_probe_does_not_close_when_measured_tcp_is_below_the_floor():
    class LowTrackingSlab(SlabPlant):
        def move_to(self, xyz, **kwargs):
            result = super().move_to(xyz, **kwargs)
            if kwargs["path"] == "line":
                # A 0.6 mm tracking error satisfies the position tolerance but violates
                # the independent floor. The open gripper must stay open.
                self.xyz = (*self.xyz[:2], xyz[2] - 0.0006)
                result.update(final_xyz=self.xyz, dist_to_target_m=0.0006)
            return result

    slab = LowTrackingSlab(0.004, 40)
    verdict, _ = acquire(slab, ["flat slab"], CAL)
    assert verdict.reason == "acquire_grasp_failed:probe_tcp_below_clearance"
    assert slab.closes == [(False, 0.0)]
    assert slab.is_open and slab.limit - slab.step >= 12


def test_failed_transfer_after_probe_does_not_start_another_acquire():
    class CarryRefusedSlab(SlabPlant):
        def move_to(self, xyz, **kwargs):
            if xyz[0] != CENTER[0]:
                return {"reached": False, "ik_error": "carry path is unreachable"}
            return super().move_to(xyz, **kwargs)

    slab = CarryRefusedSlab(0.008, 40)
    memory = EpisodeMemory()
    verdict = pick_and_place(slab, ["flat slab"], (0.1, 0.08), CAL, memory=memory)
    assert verdict.reason.startswith("transfer_carry_failed:")
    assert sum(entry.action == "locate" for entry in memory.rollouts) == 1
    assert slab.holding and slab.limit - slab.step >= 12
