# Parameter provenance for Agent Track §5

The evidence predicates, mechanisms, and release guards consume calibrated geometry, camera
observations, controller feedback, and native action counts. The inputs to these calculations are
the same for every scene. This audit covers the numerical settings in `src/longmech/evidence/`,
`src/longmech/mechanisms/`, and `src/longmech/runtime/guards.py`. The sources are the local
embodiment and controller implementation, the uncertainty model, and geometry-only tests. Where
an inherited default has no recorded fit, the tables give its engineering rationale and identify
it as a policy setting. Exact device calibrations should be distinguished from those settings.

## Embodiment and measurement references

- **Fingertip clearance.** The adapter's TCP lies 145 mm forward of the wrist and the fingertip
  lies 158 mm forward. At the upright pose the tip extends `158 − 145 = 13 mm` below the TCP.
  The kinematics check requires 2 mm of fingertip clearance above the table, giving `13 + 2 =
  15 mm` of upright TCP clearance. `Calibration.table_z` supplies the table datum. The calibrated
  reach envelope, arm bases, home pose, and camera matrices are inputs to the mechanism.
  [`kinematics.py`](../src/longmech/protocol/robodojo/kinematics.py)
- **Jaw opening and width.** For normalized opening `o`, the device description gives
  `w ≈ 0.002 + 0.109 × o` m. The adapter uses the fit `w = 0.0023 + 0.1091 × o` m and documents
  five geometric width observations with errors within 0.5 mm. A close on air reports `holding=False`
  and `width_m=0.0`. That zero is a receipt sentinel. The `0.01` opening threshold (`HOLD_MIN_OPENING`
  / `GRIP_HOLD_OPENING_MIN`) comes from the adapter's measured empty-close channel (`w ≈ 3.39 mm`
  nominal floor; objects thinner than `3.4 mm` sit below the sensor resolution floor and are
  treated as empty). Host opening observation tracks any closing/partial-close intent
  (`target < previous` or held squeeze below `measured`), not only `target == 0.0`.
  [`tools.py`](../src/longmech/protocol/robodojo/tools.py)
  [`robot.py`](../src/longmech/protocol/robodojo/robot.py)
- **IK and arrival.** The solver's ordinary position and rotation convergence tolerances are
  2 mm and 1°. Its early exit uses one quarter of each requested tolerance. The tight contact
  solver requests 0.2 mm (`IK_TOL_MM` in millimetres, `SERVO_POS_TOL_M=0.0002` in mechanism code),
  so a seed within 0.05 mm can be reused. The ordinary motion reporter allows 10 mm and 5° for
  measured arrival after actuation and settling.
  [`kinematics.py`](../src/longmech/protocol/robodojo/kinematics.py)
  [`servo.py`](../src/longmech/protocol/robodojo/servo.py)
  [`tools.py`](../src/longmech/protocol/robodojo/tools.py)
- **Multi-view propagation.** A transverse pixel error at range `d` has scale `d × σ_px / f_px`.
  For ray `i` with unit direction `u_i`, use `P_i = I − u_i u_iᵀ` and let `s_i` be the
  quadrature sum of the angular error at its range and the point-to-ray RMS disagreement. The
  triangulation covariance is `C = (Σ_i P_i / s_i²)⁻¹`, with `σ_m = √trace(C)` in metres.
  The depth and plane estimators instead propagate pixel and depth or plane-height uncertainty
  through their respective Jacobians. The mechanism uses `3 × σ_m` as a spatial search allowance
  and `2 × σ_m` for some automatic defaults. `σ_m` is a first-order RMS displacement and the
  covariance model assumes independent errors. A shared calibration bias needs its own allowance.
  [`covariance.py`](../src/longmech/protocol/robodojo/covariance.py)
- **Units.** Mechanics use metres, public orientation uses degrees, and trigonometric functions
  use radians. Multiply by 1000 for millimetre evidence. One action is one native update.
  Move and grip calls can each consume several actions.

## Evidence settings and strong Kleene three-valued gate algebra

All evidence reducers (`Gate.all(*gates)` in `src/longmech/evidence/types.py`, schema evaluation in
`src/longmech/evidence/schema.py`, and host `PlacementGuard._verdict()` in
`src/longmech/runtime/guards.py`) use a single strong Kleene conjunction order:

- **`KLEENE_ORDER = ("false", "provisional", "true")`** (`schema.STATUSES = KLEENE_ORDER`),
  representing `false (refused) ≺ provisional ≺ true (pass)`.
- **Conjunction semantics**:
  1. If any predicate observes a physical violation (`passed is False` / `"refused"`), the
     combined gate immediately returns `False` (`"false"` / `"refused"`). Missing channels never
     mask an observed violation (they remain logged in `evidence_gap`).
  2. Otherwise, if any required sensor channel is unavailable (`passed is None` / `"provisional"`),
     the combined gate returns `None` (`"provisional"`).
  3. Otherwise, all predicates hold and the gate returns `True` (`"true"` / `"pass"`).
- **Placement evidence schemas (`SCHEMAS` / `ALIASES`)**: `"place"` (default planar),
  `"place-container"` (`footprint is true and cavity is true`), `"place-hanging"`
  (`engagement is true and contact is true`), and `"place-seated"`
  (`depth_mm >= depth_bar_mm and contact is true`), aliased from
  `planar`, `container`, `hanging`, and `seated_insertion`.

| Location and setting | Value and rationale |
| --- | --- |
| `verify.py` `POSITION_TOL_M`, `ANGLE_TOL_DEG` | `0.01 m`, `5°`. These mirror the adapter's measured arrival envelope. `verify_placement` also uses this envelope by default when judging fresh XY and optional heading evidence. |
| `verify.py` `tolerance_m` and `spine.py` `width_tolerance_m` | `0.01 m`. The comparison is between an observed extent and an affine conversion of finger separation. A 10 mm mismatch corresponds to `10/109.1 ≈ 0.092` of the opening range. For independently measured edges the propagated width error is `σ_w ≈ √(σ_left² + σ_right²)`. Allowing 0.5 mm fit error leaves 9.5 mm for the vision term, about `3 × 3.2 mm`. This is an interpretation of the fixed legacy allowance. The gate also requires a hold receipt. |
| `read.py`, `types.py`, and `spine.py` confidence defaults | `min_score=0.2` is a legacy segmenter admission setting with no recorded reliability calibration. It is a model score. Two views are the minimum for strong spatial evidence and the default in acquisition and relook. `min_views=0` disables the explicit view-count gate in general reads and the post-release relook. The geometry and contradiction checks still apply. A missing or unreadable count reports zero. |
| `schema.py` grasp predicate | `GRASP_LIFT_M=0.003 m` is the two half-step verification lift. `GRASP_LIFT_BAR_MM=3 mm` is its nominal strict `>` bar. A host calibration pin accepts a finite bar in `[0, 3)` mm derived from measured lift repeatability. Equality to the nominal lift does not satisfy `>`. `opening_max=0.9` mirrors the adapter's open, interchangeable-jaw threshold. It bounds the schema channel from above, while the separate mechanical hold checks bound it from below. |
| `schema.py` insertion and press predicates | Default `depth_bar_mm=0` is the neutral forward-depth fallback. The servo supplies `max(0, requested depth − 2 mm)`. Insertion's `lateral_tol_mm=3` and `axis_tol_deg=2` are legacy fallback bands for precision evidence. The axis band allows twice the nominal 1° IK rotation tolerance. The 3 mm band has the scale of the minimum depth and is overridden by the contact tolerance. The predicates retain gaps when a channel is unavailable. |
| `schema.py` turn predicate | `requested_deg=0` is the neutral fallback. The servo passes the requested angle. `turn_tol_deg=3°` mirrors the turn controller. |
| `verify.py` movement and unchanged-width tests | Positive `steps_used` plus more than `1e-6 m` change distinguishes motion from a no-op. The optional before/after width check treats changes below `1e-6 m` as unchanged. A micrometre is below the device's reported spatial precision. These are numerical equality allowances. |
| `read.py` point sets | A plane needs three finite, non-collinear XYZ points. The centred `N × 3` cloud must have a second singular value above `ε_machine × max(N, 3) × largest singular value`. An extent needs at least two points and is a max-minus-min projection in the footprint plane. |
| `types.py`, `read.py`, and `verify.py` accounting | Action counts are non-negative integers. Counters begin at zero and remaining time is clamped to zero. An unknown limit stays unknown. Missing move distance, orientation error, and used-step fields have zero as the legacy normalizer fallback, with reached, blocked, and IK status evaluated separately. |

[`verify.py`](../src/longmech/evidence/verify.py)
[`schema.py`](../src/longmech/evidence/schema.py)
[`types.py`](../src/longmech/evidence/types.py)
[`read.py`](../src/longmech/evidence/read.py)

## Acquire, carry, and re-observe

| Location and setting | Value and rationale |
| --- | --- |
| `geometry.py` `grasp_pose` and `spine.py` acquisition defaults | `depth_fraction=0.5` aims halfway down the sighted height. The legacy penetration clamp is `4–45 mm`. The shallow end is twice nominal position IK tolerance and the deep end caps the distance below the observed top. `wrist_clearance_m=8 mm` is the legacy TCP planning floor. The adapter's collision checks still apply. Empty-close probes use a higher floor. |
| `top_graspable` and side-grasp geometry | `4–250 mm` is the nominal top-grasp height band. `0–90 mm` is the permitted width band. A 90 mm width consumes about 80% of the normalized opening range on the device fit, leaving 21.4 mm relative to full open. The top grasp also has to fit below the observed top. The side grasp targets half-height. Its optional standoff defaults to zero and is bounded by `max(height, 2 mm)`, with 2 mm the nominal IK position scale. The side pose helper's legacy pitch argument defaults to 0° and has no role in the XYZ calculation. The height and width bands are planning policy. |
| `geometry.py` and `spine.py` hover, lift, release | `hover_m=0.08` clears the observed top for an approach. `lift_m=0.06` creates space for checking retention and travelling at a higher elevation. They are four and three nominal 20 mm line-planner increments, respectively. The two distances are legacy travel allowances. `clearance_m=0` adds no gap to the grasp height when no explicit release height is provided. |
| `geometry.py` orientation and reach | 90° points the gripper down. Default reach accepts pitch within ±90° after wrapping. `wrap_pi` uses the 360° period and the 180° half-period, `orient` uses zero roll by default, and relative placement error uses the same full-circle period. A missing heading has a zero fallback only where the caller permits it. |
| `spine.py` `FINGERS_APART` | `0.01` normalized opening, inherited from the empty-close discriminator in the jaw calibration. It is tested on a fresh grip state after lifting. |
| `spine.py` `place_tol_m`, `place_tol_deg` | `0.012 m`, `8°`. The fixed post-release allowance can be budgeted as the 10 mm arrival band plus one 2 mm footprint grid cell, and the 5° arrival band plus 3° of observed-axis allowance. No historical fit is recorded for these sums. The underlying uncertainty depends on the sighting and object extent. For two independently measured endpoints, small-angle heading error scales as `√2 × σ_endpoint / length` radians. |
| `spine.py` homing and retry counts | `HOME_TRIES=3` (at least one if overridden) bounds a homing request to the initial call and two retries. `max_attempts=2`, `descend_retries=2`, and `locate_attempts=2` bound reacquisition, alternate descents, and relooks. `locate_with_relook` defaults to two passes and clamps them to at least one. Acquisition considers up to two calibrated arms, choosing the nearest base by default. These counts limit repeated planning and action costs. |
| `spine.py` IK fallbacks | The top branch tries the requested pitch, then `80°, 70°, 55°, 30°` on table collisions. Depth fractions scale by `max(1 − 0.34 × retry, 0)`, giving about full, two-thirds, and one-third nominal penetration across the three default candidates. A `1e-6 m` pose duplicate is skipped. The side branch samples mid-height, the midpoint between it and the top, and `max(mid, top − 2 mm)`. It tries `0°, 30°, 55°, 70°, 80°, 90°` and the requested pitch, at the centre and with a bearing offset clamped to `10–30 mm` from the observed width. These sets bound the pose candidates and reuse the nominal IK distance scale. |
| `spine.py` `min_budget` | `12` native actions is the default reserve in recovery, acquisition, and placement. Ten cover the gripper stroke cap and two allow for motion after the stroke. Longer release paths can require a larger caller-supplied reserve. Recovery checks available actions after an empty close and requires strictly more than `min_budget + 8` before entering the search. Each probe then accounts for its own worst-case open, descend, close, and lift costs. |
| `geometry.py` micro-descent | Deltas of `3/5/8 mm` are bounded increments at the IK and contact-step scale. The first matches the small retention lift, the second is two 2.5 mm advances, and the third combines the two distances. These are selected probe offsets. Each candidate is clamped at `table_z + 15.5 mm`, with 0.5 mm added to the 15 mm physical floor. Duplicate heights are tried once. |
| `geometry.py` low-height pitch and probe tolerance | Below `18 mm = 15 mm + 3 mm` of observed height a final `55°` candidate reuses the side-approach pitch, with at most three probe poses in total. Kinematically the downwards projection of the 13 mm tip extension at 55° is `13 × sin(55°) ≈ 10.6 mm`. Actual pad geometry determines the contact patch. The separate `1 mm` TCP position tolerance resolves the smallest descent increment. Before close, the measured TCP must be within that tolerance of the probe pose and at least 15 mm above the table. |
| `spine.py` native probe accounting | The native line planner previews the original jaw heading and the 180° equivalent allowed at opening `≥0.9`. It reserves the largest valid waypoint count plus eight settling actions, and ten per grip stroke. The live native action count governs each check, including a new estimate before lift. Other devices can declare worst-case line and grip costs and provide a live counter. Unknown costs or remaining budgets skip recovery. `KEEP=0`, `CLOSE=1`, and `OPEN=−1` are fallback device command codes. |

[`geometry.py`](../src/longmech/mechanisms/geometry.py)
[`spine.py`](../src/longmech/mechanisms/spine.py)
[`tools.py`](../src/longmech/protocol/robodojo/tools.py)
[`native.py`](../src/longmech/protocol/robodojo/native.py)

## Contact servo (unified `ContactBackend` controller)

Both generic mechanisms and the RoboDojo deployment adapter (`RoboDojoContactBackend(ContactBackend)`
in `src/longmech/protocol/robodojo/servo.py`) share a single set of first-principles physical
parameters defined in `src/longmech/mechanisms/contact/geometry.py`. The former parallel
RoboDojo-only servo track has been eliminated; on RoboDojo the residual channel is computed via
the arm joint Jacobian `e_xyz = J(q_meas)[:3] @ (q_cmd - q_meas)` (`residual_source = "joint_jacobian"`).

| Setting | Value and first-principles derivation |
| --- | --- |
| `SERVO_POS_TOL_M` | `0.0002 m` (`0.2 mm`) — ARX-X5 tight numerical IK convergence tolerance (`pos_tol`). |
| `ARRIVE_SLACK_M` | `0.0001 m` (`0.1 mm`) — `0.5 × SERVO_POS_TOL_M`; stops retries once residual falls below twice the tight IK early-exit scale (`0.05 mm`). |
| `PROBE_STEP_M`, `ADVANCE_STEP_M` | `0.0005 m` (`0.5 mm/action = 2.5 × SERVO_POS_TOL_M`) in the probe zone and as the post-contact admittance floor; `0.0025 m` (`2.5 mm/action = 12.5 × SERVO_POS_TOL_M`, i.e., `62.5 mm/s` at 25 Hz) in free-space approach. |
| `TOUCH_FLOOR_M`, `CONTACT_STEPS`, `STALL_FACTOR` | Free-space residual baseline is the 95th percentile (`baseline_p95`) of up to five unloaded steps. Touch threshold is `max(3 × baseline_p95, TOUCH_FLOOR_M)` with `TOUCH_FLOOR_M = 3 × SERVO_POS_TOL_M = 0.0006 m` (`0.6 mm`). `CONTACT_STEPS = 2` consecutive axial samples above `touch` reject single-tick jitter. `STALL_FACTOR = 3.0`: two consecutive samples with `|e_along| > 3 × touch` trigger one `1 mm` backoff (bounded by half the requested depth) + retry, then stall. Travel deeper than `0.5 mm` with residual `≤ 0.5 × touch` records engagement. |
| Probe zone and admittance rate | Slow probing starts `min(max(3σ_m, 3 mm), SEARCH_MAX_RADIUS_M)` (capped at `15 mm`) before the measured plane and ends `1 mm` past it (`2 × PROBE_STEP_M`). After contact the step scales as `2.5 mm / (1 + |e_along| / (2 × touch))`, clamped to `[0.5, 2.5] mm` with a `1e-9 m` denominator floor. |
| `PULL_BACK_M`, `PULL_ACTIONS`, `PULL_FRACTION`, `DEPTH_SLACK_M` | `PULL_BACK_M = 0.002 m` (`2 mm`) over `PULL_ACTIONS = 4` steps (`0.5 mm` each). Pull verification requires the mean of all four residual norms to reach `PULL_FRACTION × touch = 1.5 × touch`, and also triggers on shallow blind-socket floor stalls after `≥ min(10 mm, 0.5 × depth_m)` bore travel. `DEPTH_SLACK_M = 0.002 m` (`2 mm`) matches the ordinary IK convergence scale to absorb travel lag. |
| `SEARCH_TRIGGER_M`, `SEARCH_MAX_POINTS`, `SEARCH_PRESS_M`, `SEARCH_MIN_STEP_M`, `SEARCH_ACTIONS_PER_POINT`, `SEARCH_MAX_RADIUS_M` | After `SEARCH_TRIGGER_M = 0.004 m` (`4 mm`) of blocked advance, lateral search explores at `search_radius(tol, sigma) = min(max(2 × sigma, tol), SEARCH_MAX_RADIUS_M)` with `SEARCH_MAX_RADIUS_M = 0.015 m` (`15 mm`) and clearance-bounded spacing `search_step(sigma, tol) = min(max(SEARCH_MIN_STEP_M, 0.75 × tol), max(SEARCH_MIN_STEP_M, 0.5 × sigma))` where `SEARCH_MIN_STEP_M = 4 × SERVO_POS_TOL_M = 0.0008 m` (`0.8 mm`). Bounded to `SEARCH_MAX_POINTS = 49` points at `SEARCH_ACTIONS_PER_POINT = 2` actions/point (lateral move + `SEARCH_PRESS_M = 0.001 m` inward probe). |
| `MAX_SERVO_TRAVEL_M`, validation and automatic defaults | `MAX_SERVO_TRAVEL_M = 0.08 m` (`80 mm`). Explicit depth is `1–80 mm`, tolerance `0.5–10 mm`, `σ_m` `0–50 mm`, turn `0–180°` (positive required in turn mode), and actions `4–120`. Default `σ_m = 0` and default axis `(0, 0, −1)`. Automatic depth in `insert`/`place` is nominal `20 mm` (else `MAX_SERVO_TRAVEL_M = 80 mm`); automatic tolerance is nominal `3 mm` (`σ_m` widens `search_radius` and `probe_zone` without inflating physical clearance or depth). |
| Standoff, `MAX_APPROACH_SHARE`, and forecast | Standoff is `min(30 mm, depth + 20 mm)`; approach arrives within `2 mm` Cartesian error using at most `max(3, floor(max_steps / MAX_APPROACH_SHARE))` actions (`MAX_APPROACH_SHARE = 3`). Uncapped action forecast sums `max(1, ceil(distance / 2.5 mm))` approach steps, slow-probe + fast pre-probe + admittance post-probe (`2.5 mm` or `2.5/2.5 = 1.0 mm` per step in `insert`/`press`) contact steps, actual lateral search points (`2` actions/point) + post-search insertion descent when search is enabled, and primitive `reserve` (`grasp=14`, `place=16`, `insert=6`, `press=4`), clamped to the fixed local stage budget `4–60` (`AUTO_MAX_SERVO_STEPS = 60`; `turn` uses `ceil(deg / 5°) + 8`; explicit caller `max_steps` accepts `4–120`). |
| Press plateau | Three consecutive post-contact admittance samples with `|e_along| > touch`, stationary travel (`Δt ≤ 2 × SERVO_POS_TOL_M = 0.4 mm`), and spread `≤ 0.15 × max` trigger early exit and qualify as sustained resistance plateau (10 µm trace quantization), aligning `depth_bar_mm` to `min(depth, depth_m) − DEPTH_SLACK_M` on seated plateau runs. |
| `GRIP_STILL`, `GRIP_MAX_ACTIONS`, `HOLD_WIDTH_MIN_M` | Grip stroke stops after `≥ 2` actions when `Δopening < GRIP_STILL = 0.004` (`≈ 0.44 mm` on the jaw fit), or at `GRIP_MAX_ACTIONS = 10` actions. `HOLD_WIDTH_MIN_M = 0.003 m` (`3 mm`) sits above the `2.3 mm` fitted zero-opening intercept. Post-lift opening drop `> 0.02` (`≈ 2.18 mm`) counts as slip. |
| `GRASP_RESERVE`, `PLACE_RESERVE`, `INSERT_RESERVE` | `GRASP_RESERVE = 14` (`10` close + `2` lift + `2` margin); `PLACE_RESERVE = 16` (`10` open + `4` withdraw + `2` margin); `INSERT_RESERVE = 6` (`4` pull + `2` margin). Lateral search truncates to points fitting outside the reserve. |
| `GRASP_LIFT_M`, `PLACE_LIFT_M` and release | `GRASP_LIFT_M = 0.003 m` (`2 × 1.5 mm` verification lift); `PLACE_LIFT_M = 0.01 m` (`4 × 2.5 mm` withdrawal). Mechanical release requires opening `≥ 0.8` (`89.6 mm` nominal gap) and measured withdrawal `≥ 0.8 × 10 mm = 8 mm`, supplemented by host release/landing guards when enabled. |
| `TURN_STEP_DEG`, `TURN_BACKOFF_DEG`, `TURN_CAP_FACTOR`, `TURN_TOL_DEG` | `TURN_STEP_DEG = 5.0°` (ordinary arrival angle), `TURN_BACKOFF_DEG = 2.0°` on residual `> TURN_CAP_FACTOR × touch` (`3.0 × touch`, max 3 stalls), `TURN_TOL_DEG = 3.0°` angular completion slack. |
| Evaluator horizon isolation | `ContactServo` and `run_contract` use only the contract's own validated `max_steps` (`4–60` automatic local stage budget via `AUTO_MAX_SERVO_STEPS`, `4–120` explicit) and never read or infer any evaluator step horizon (`TASK_ENV.step_lim`). |

## Multi-view wrist local feature refiner (`refine_target`)

Active on generic `mode in ("insert", "press")` when `AgentConfig.enable_refinement=True`
(`src/longmech/protocol/robodojo/refine.py`, wired through `NativeBackend` and
`RoboDojoContactBackend`; in `freeze08`, axial probe diagnostics run in `shadow-only` telemetry mode without mutating policy targets). Read-only (`0` native actions); zero task-name or object-name branches.

| Setting | Value and first-principles derivation |
| --- | --- |
| `REFINEMENT_CAMERAS` | `("cam_left_wrist", "cam_right_wrist", "cam_head")` — whitelisted RGB cameras only, prioritizing close-up wrist baselines; any non-whitelisted camera is ignored. |
| `TCP_OCCLUSION_PROXIMITY_M`, `AXIAL_PROBE_OFFSETS_M` | `TCP_OCCLUSION_PROXIMITY_M = 0.045 m` masks unmodeled foreground/held-tool geometry within `45 mm` of the live TCP (`~2.25×` nominal 20 mm grasp standoff) during wrist-view projection; `AXIAL_PROBE_OFFSETS_M = (0.035, 0.065, 0.095, 0.125, 0.155) m` samples uniform `30 mm` increments (`1.5×` nominal line-planner step) along the coarse insertion axis up to `155 mm` for shadow diagnostic profiling. |
| Local 3D ROI radius (`MIN_ROI_M`, `MAX_ROI_M`) | `MIN_ROI_M = 0.025 m` to `MAX_ROI_M = 0.032 m` (`25–32 mm`, aligned with `ContactServo`'s `25 mm` refinement acceptance envelope) around coarse `target_xyz`, scaled from `tol_m`, projected via camera intrinsics/extrinsics (`sight.head_view` / `sight.wrist_view`) with robot self-occlusion masked (`sight.robot_pixels`). |
| Multi-view triangulation gates | Requires `≥ 2` unoccluded views with minimum baseline ray intersection angle `≥ 5.0°` (bounding triangulation conditioning `1 / sin(θ)`), ray triangulation RMS `≤ 3.0 mm`, and pixel reprojection error `≤ 2.5 px` on sub-pixel structure-tensor corners / gradient-energy centroids. |
| Cross-view photometric gate | Tangent-plane-warped local patch zero-mean normalized cross-correlation (ZNCC) `≥ 0.50` to reject false cross-view feature matches under illumination shifts. |
| Acceptance envelope & fallback | Accepts only finite 3D updates with displacement `≤ max(0.025 m, 3 × σ_m)` (covering coarse centroid bias within the `30 mm` approach standoff plus `3σ_m` ray covariance). Missing overlap, low confidence, or out-of-envelope estimates return `None` (unchanged coarse target) with structured `refinement_telemetry` (`status`, `cameras_considered`, `cameras_used`, `views_used`, `confidence`, `triangulation_rms_mm`, `reproj_error_px`, `ray_angle_deg`, `delta_mm`, `reason`). |

The residual baseline is measured in free space during the same contract. The multiplier on that
baseline is distinct from the three-sigma spatial allowance on a multi-view target. In particular,
three times a short-window 95th percentile is a controller threshold and has no Gaussian coverage
interpretation. The contract logs caller or automatic parameter sources and records the original
coarse input separately from the accepted refinement in the result.
[`contact/geometry.py`](../src/longmech/mechanisms/contact/geometry.py)
[`contact/servo.py`](../src/longmech/mechanisms/contact/servo.py)
[`contact/tool.py`](../src/longmech/mechanisms/contact/tool.py)
[`protocol/robodojo/servo.py`](../src/longmech/protocol/robodojo/servo.py)
[`protocol/robodojo/refine.py`](../src/longmech/protocol/robodojo/refine.py)

## Host release and landing guards (geometry-typed `PlacementGuard`)

`PlacementGuard` (`src/longmech/runtime/guards.py`) decouples release and landing verification
from planar-vertical-only assumptions by specializing predicates strictly on generic support
geometry (`SupportGeometry(str, Enum)` with members `PLANAR = "planar"`,
`CONTAINER = "container"`, `HANGING = "hanging"`, `SEATED_INSERTION = "seated_insertion"`,
`SUPPORT_GEOMETRIES`, `normalize_support_geometry()`, `resolve_support_geometry()`, and
`cavity_containment()`).

**Generic geometric inference precedence (zero task-name or object-name branches)**:
explicit `support_geometry` > `HostGuardPolicy.support_geometry` >
`receptacle_payload.support_geometry` > (`insertion_depth_m` or `target_depth_m` → `seated_insertion`;
else `support_anchor_xyz`, `engagement_distance_m`, or `contact_engaged` → `hanging`; else positive
`cavity_depth_m` or `cavity_rim_z` → `container`; else `planar`).

All guard verdicts reduce directly through `Gate.all` under strong Kleene order
`false (refused) ≺ provisional ≺ true (pass)` (mapping `fail → False ("refused")`,
`unknown → None ("provisional")`, `pass → True ("pass")`). Under guarded release
(`host_guards: true` or `LONGMECH_RELEASE_GUARD=1`), both `"refused"` and `"provisional"`
block opening so unverified releases are prevented while observed violations are never masked.

### Shared guard constants

| Setting | Value and first-principles derivation |
| --- | --- |
| `GRIP_HOLD_OPENING_MIN` | `0.01` — empty-close threshold in the ARX-X5 jaw opening channel (`≈ 3.39 mm` nominal gap on the affine fit). Guarded release requires a measured opening strictly above it. |
| `FOOTPRINT_MARGIN_M` | `0.0 m` — neutral geometric centre-in-footprint rule (rotating XY offset into support bearing and comparing each coordinate to half-extent minus margin). |
| `MIN_RECEPTACLE_M` | `0.02 m` (`20 mm`) — minimum footprint extent spanning ten `2 mm` measurement cells before treating a sighted surface as a physical support. |
| `NativeBackend` jaw & support bounds (`_MAX_JAW_SPAN_M`, `_MAX_HELD_HALF_SPAN_M`, `_MAX_BAR_HALF_SPAN_M`, `_MAX_TOP_GRASP_HEIGHT_M`, `_SIGHTING_MATCH_RADIUS_M`) | `_MAX_JAW_SPAN_M = 0.12 m` bounds the open ARX-X5 jaw envelope (`GRIP_ZERO_M + GRIP_SPAN_M × 1.0 = 0.1114 m` plus pad bevel; upstream `tools.py` constants `GRIP_ZERO_M = 0.0023`, `GRIP_SPAN_M = 0.1091`, `HOLD_MIN_OPENING = 0.01`, `OPEN_FOR_HALF_TURN = 0.9`, `ROUND_*`, and `ROUGH_MATCH = 0.9` are inherited unchanged from public `PyRUA-Lean@3cb319e`). `_MAX_HELD_HALF_SPAN_M = 0.5 × _MAX_JAW_SPAN_M = 0.06 m` bounds held-part half-span; `_MAX_BAR_HALF_SPAN_M = 0.025 m` equals one coarse Cartesian motion step (`10 × ADVANCE_STEP_M`) for slender support rods; `_MAX_TOP_GRASP_HEIGHT_M = 0.25 m` matches `spine.top_graspable.max_height_m`; `_SIGHTING_MATCH_RADIUS_M = 0.045 m` sums `2 × MOVE_TOL_M` (`20 mm`) and one `25 mm` coarse step. |

### Geometry-family release & landing thresholds

| Support geometry | Predicates & constants | First-principles derivation |
| --- | --- | --- |
| **`planar`** (flat tabletop / receptacle support) | Release: `holding`, `upright` (`ᾱ ≤ UPRIGHT_TOL_DEG = 7.0°`), `object_footprint`, `receptacle_footprint`, `in_footprint`, `support_height` (`\|z_rel − z_r\| ≤ SUPPORT_TOL_M = 0.02 m`). Landing adds `standing_shape` (`STANDING_RATIO_FACTOR = 1.5`, `STANDING_RATIO_SLACK = 0.12`) and `above_seat` (`MIN_ABOVE_SEAT_M = 0.004 m`). | `UPRIGHT_TOL_DEG = 7.0°` budgets the `5°` ordinary arrival band plus `2°` alignment allowance (`100 × tan(7°) ≈ 12.3 mm` lean over a `100 mm` span). `SUPPORT_TOL_M = 0.02 m` is twice the `10 mm` ordinary arrival allowance (`√(σ_TCP² + σ_support²)` scale) constraining pre-release gripper height. `MIN_ABOVE_SEAT_M = 0.004 m` aligns post-release landed top height with the `4 mm` multi-view seed floor (`SEED_HEIGHTS_M[0]`) so thin planar objects (`4–19 mm`) pass while collapsed/flush masks (`< 4 mm`) are rejected. `STANDING_RATIO_FACTOR = 1.5` and `STANDING_RATIO_SLACK = 0.12` bound top-view aspect-ratio stability. |
| **`container`** (volumetric cavity / deep bin / basket drop-in) | Release: `holding`, `object_footprint`, `receptacle_footprint`, `in_footprint`, `cavity_height` (`z_floor − SUPPORT_TOL_M ≤ z_rel ≤ z_rim + CONTAINER_DROP_CLEARANCE_M` with `CONTAINER_DROP_CLEARANCE_M = 0.10 m`; no `7°` verticality or bottom-floor contact requirement). Landing: `object_footprint`, `in_footprint`, `cavity_containment`. | `CONTAINER_DROP_CLEARANCE_M = 0.10 m` equals the `0.08 m` (`hover_m`) approach clearance above the cavity rim plus one `0.02 m` (`SUPPORT_TOL_M`) arrival/height uncertainty band, preventing mid-air drops above the cavity while permitting natural volumetric drop-in at any orientation inside the 3D aperture. |
| **`hanging`** (hook / rod / peg engagement) | Release: `holding`, `engagement_proximity` (`d_eng ≤ HANGING_ENGAGE_TOL_M = 0.03 m`), `contact_engaged` (non-vertical orientation permitted). Landing: `object_footprint`, `hanging_retention` (`xy ≤ HANGING_LANDING_XY_TOL_M = 0.06 m`, `\|z_drop\| ≤ HANGING_DROP_TOL_M = 0.08 m`). | `HANGING_ENGAGE_TOL_M = 0.03 m` sums `SUPPORT_TOL_M` (`0.02 m`) and the ordinary `0.01 m` arrival tolerance for hook/peg proximity. `HANGING_LANDING_XY_TOL_M = 0.06 m` and `HANGING_DROP_TOL_M = 0.08 m` match the `lift_m = 0.06 m` and `hover_m = 0.08 m` kinematic displacement scales to accommodate gravity settling on a hook or rod after jaw opening while rejecting free-fall drops. |
| **`seated_insertion`** (verified depth insertion release) | Release: `holding`, `seated_depth` (`d_ins ≥ max(0, d_target − INSERTION_DEPTH_SLACK_M)` with `INSERTION_DEPTH_SLACK_M = 0.002 m`), `contact_engaged`, optional `insertion_alignment` (`INSERTION_LATERAL_TOL_M = 0.003 m`, `INSERTION_AXIS_TOL_DEG = 2.0°`). Landing: `seated_depth`/`contact_engaged` and/or `seated_retention` (`shift ≤ INSERTION_RETENTION_TOL_M = 0.02 m`). | `INSERTION_DEPTH_SLACK_M = 0.002 m` matches `DEPTH_SLACK_M` / ordinary IK convergence scale (`2 mm`). `INSERTION_AXIS_TOL_DEG = 2.0°` is twice the `1°` IK rotation tolerance; `INSERTION_LATERAL_TOL_M = 0.003 m` matches the minimum insertion depth scale (`3 mm`). `INSERTION_RETENTION_TOL_M = 0.02 m` matches `SUPPORT_TOL_M` to detect post-release ejection or pop-out. |

The host binds the guard and validates finite, non-negative tolerances. `LONGMECH_RELEASE_GUARD`
accepts `0` and `1` as boolean encodings alongside the documented words. Guard configuration comes
from the host binding or its environment pin. [`guards.py`](../src/longmech/runtime/guards.py)

## Numerical conventions across the audited paths

- Vectors are XYZ triples and rigid transforms are `4 × 4` homogeneous matrices. The rotation
  is the leading `3 × 3` block and translation is column index 3. Pinhole rays look along local
  `−Z` with image rows increasing downward. A zero focal length, zero projection depth, or
  a ray/plane denominator smaller than `1e-9` is rejected. Fractions of `1/2` in footprint and
  pose geometry form midpoints or half-extents. The angle wrap and axis basis use standard
  unit-vector, dot-product, and full-circle identities.
- Contact axes and angular extraction use a `1e-9` near-zero norm or angle cutoff. The basis
  switches helpers at an absolute dot product above `0.9` to avoid nearly parallel vectors.
  Angle inversion clamps cosine to `[−1, 1]` and uses `(trace(R) − 1)/2`. The guard uses `1e-9`
  for a degenerate wrist axis or footprint denominator and `1e-12` for a degenerate release
  direction. A degenerate aspect ratio falls back to `1` (square). A non-positive measured
  height or extent is invalid. Unit values and sign constants encode geometry or sentinels.
- The spiral starts at zero, with pitch per turn divided by `2π`. Its arclength uses the
  Archimedean spiral integral, brackets by doubling from angle 1 up to the `1e6` safeguard, and
  uses 80 bisections. The line search alternates positive and negative offsets of equal magnitude.
  Both clamp radius at zero, spacing at `1e-6 m`, and point count at one, allowing `1e-12 m`
  for rounding at the radius boundary. Contact and turn loops use a `1e-9` progress epsilon.
  Counters, attempt indices, and slice offsets begin at zero or one according to their convention.
- Evidence message distances and grasp widths use four decimal places in metres and angles
  use one in degrees. Contact traces round metre samples to five places, including the press
  plateau inputs. Events report direction components to four places and magnitude to two in
  millimetres. Servo results give depth and turn to one place, resistance to five in metres,
  and baseline and touch to three in millimetres. Grasp lift rounds to nine places in
  millimetres before the strict threshold check to suppress floating-point roundoff. Refined
  XYZ and shift are reported without additional rounding. Guard evidence rounds metre dimensions
  and heights to five places, footprint margins and edge distances to six, angles to two, and
  openings, axis elements, and aspect ratios to four. The schema renders thresholds with the
  default general numeric format. These precisions describe serialization or numerical handling.

## Geometry-only verification

The pinhole rig varies aperture diameter from 4 to 10 mm, radial pixel jitter from 0.5 to
1.5 px, and coarse centroid offset from 8 to 15 mm. Independent camera rays recover the local
feature and the sleeve plant checks it by actual pin clearance and contact response. The slab
plant varies thickness from 4 to 14 mm and uses pad projection against a table and an actual
slab surface. The handover plant uses swept pad boxes and a 4 mm rod to compare signed
inter-arm clearance and continuous geometric grip. These fixture dimensions define the test
cases and are independent of the production defaults. No evaluator thresholds, benchmark task
identifiers, or task-specific rollouts enter the calculations or plants.
[`tests/synthetic/`](../tests/synthetic/)
