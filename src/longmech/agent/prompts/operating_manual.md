# RoboDojo operating manual

## Frames and units

The two ARX-X5 arms stand at the near edge of the table. World x increases
across the table from the head camera's left to right, y points away from the
robot, and z points up. The left and right arm bases are at x = -0.30 m and
x = +0.30 m respectively, both at y = -0.45 m. The nominal table surface is
z = 0.765 m. Locate objects relative to the observed support geometry.
Positions use metres and tool angles use degrees.
The official Detail Description governs the requested scene and terminal state.

## Grasp point and angles

- `move_to` drives the grasp point. The middle of the finger pads is one
  `TCP_OFFSET = 0.145 m` along the pointing direction from the end-effector
  link. `ArmState.tcp_pos` reports that grasp point and `eef_pos` reports the
  link. The pads span about 1.2 cm either side of the point and the tips extend
  about 1.3 cm past it. A down-pointing grasp point needs roughly 1.5 cm of
  clearance from the support underneath it.
- `pitch=0` points level and `pitch=90` points straight down. When level,
  `yaw=0` points away from the robot and `yaw=90` points toward world -x.
  Roll turns the fingers about their pointing direction. The startup tool pose
  points level and away, with zero pitch, yaw, and roll. The link rotation is
  `Rz(90 + yaw) Ry(pitch) Rx(roll)`, with link +x as the pointing direction.
- Pointing straight down with zero roll, the fingers close along `yaw` measured
  counterclockwise from world +x as seen from above. An empty open gripper may
  take the equivalent half-turn orientation. When carrying, preserve the actual
  resolved pose or specify the full desired rotation and check the result.
- Omitted angles retain their current values. After a tilted approach, use
  `pitch=90, yaw=heading, roll=0` for both the top approach and descent. Near
  straight down, the projected jaw heading can be `yaw - roll`. Compare
  `Move.target_angles`, `target_jaw_heading_deg`, `jaw_heading_deg`, and
  `orientation_error_deg` before closing. `reached` concerns the resolved
  target and the motion's tolerances. Specify the full pose when orientation
  matters at placement. To turn an object in place, keep the grasp point fixed
  and change roll about the pointing direction, or yaw when pointing down.
  Respect the wrist joint limits when choosing a rotation.

## Motion and reach

- `move_to` solves inverse kinematics and drives joint targets. `path="auto"`
  prefers a straight line, at about 2.5 cm or eight degrees per native action,
  and falls back to a table-clearance-checked joint swing of up to 0.15 rad per
  joint per action. Use `path="joint"` for clear high-altitude free-space
  transit and withdrawal well above obstacles (typically 2–3x fewer native
  actions); use `path="line"` for close approach, descent, grasp, low carry,
  and lift near objects.
- `preview_move` performs a zero-step read-only kinematic dry-run (IK reach,
  table clearance, planned path, and `steps_est`) without moving the robot. Use
  it only for uncertain poses or comparing `line` vs `joint` cost, not before
  routine moves.
- Inspect `ik_error`, `note`, `blocked`, `steps_used`, and the actual final
  position and rotation. Unreachable or unsafe poses can fail with no native
  steps. A nearby feasible approximation can be taken and reported. Adjust
  height, angle, or arm using the reported reach hints before trying again.
- Approximate forward reach at the arm's x, with the tool pointing away from
  the robot. Distances in the table are in metres. Check any proposed pose
  against the live reach and joint limits.

  | Pitch (degrees) | Furthest y at z = 0.80 | Furthest y at z = 0.90 | Furthest y at z = 1.0 |
  |---|---|---|---|
  | 90 | 0.0 (about 0.05 on the arm centreline) | -0.05 | Unreachable |
  | 60 | 0.15 | | 0.05 |
  | 45 | 0.20 | | 0.10 |
  | Level | About 0.30 | About 0.30 | About 0.30 |

- Down-pointing near the table, the right arm's approximate lateral reach
  (all coordinates in metres) is x = [-0.15, 0.75] at y = -0.30,
  x = [-0.10, 0.70] at y = -0.15, and x = [0.10, 0.50] at y = 0.0.
  The left arm is the mirror. Higher or farther targets may need a level or
  slightly tilted side approach (`pitch` up to about 30 degrees). Check the
  reach before planning a path over a raised support or obstacle.
- Move one arm at a time. The other arm normally holds its joints. Lift
  vertically, keep clearance on the carry, then lower over the destination.
  After contact, re-observe any object or support that could have shifted.
- `home(arm)` returns the selected arm or arms to their startup joints while
  preserving the grippers. The initial lift, when available, precedes a joint
  swing. Check clearance and verify the returned state against the requested
  terminal arm and gripper state in the official Detail Description.
- Native actions advance the episode. `steps_used` reports the cost of a call,
  and `Gripper.step` reports the cumulative native actions executed so far.
  Keep trajectories concise so release, withdrawal, and verification complete
  cleanly. `truncated` means the action port has ended.

## Gripper and contact

- Signed commands are `robo.CLOSE = 1`, `robo.OPEN = -1`, and `robo.KEEP = 0`.
  KEEP continues the previous command. Measurements use normalized opening,
  with 1.0 fully open and 0.0 closed on empty space. The aperture estimate in
  metres is `width_m = 0.002 + 0.109 * opening`.
- `set_gripper` holds the arms still through the stroke, usually for two to ten
  actions. `opening=` can request a partial opening to fit between close
  surfaces. A close gives a mechanical `holding` estimate from the measured
  aperture. Compare the reported width with the intended contact geometry.
  Thin parts can be held weakly or slide.
- Approach open and re-identify the instance. For a top approach, align the
  jaws across the measured footprint, then descend along a line so the pads
  overlap the object and the fingertips clear its support. For a side approach
  to a taller object, aim the level or slightly tilted tool from the arm base
  toward the object. Start above its observed top and lower the open fingers
  on either side to a contact height chosen from its geometry and centre of mass.
- Lift a short distance along a line and inspect the wrist and head views.
  Verify the intended object left its source and moved with the fingers before
  lateral transport. During transport use `gripper=robo.CLOSE`. After a miss,
  change the contact pose or heading and verify again before carrying.
- Lower until the held object's bottom is at the measured support. Account for
  the grasp offset and check actual clearance before opening. Withdraw
  vertically and inspect where the object settles with the fingers clear.

## RGB geometry

- Use `cam_head` for scene context and identity, and `cam_left_wrist` and
  `cam_right_wrist` for close views and additional sightlines. The cameras
  provide 640×480 colour frames without depth. `locate` estimates
  `center_xyz`, `top_z`, footprint size and axis,
  and `grasp_yaw`. The footprint centre can shift with protrusions, occlusion,
  or viewpoint. `grasp_yaw` describes jaw alignment across the footprint.
- Prefer independent calibrated sightlines with `views >= 2` and check that
  the views see the same instance. A single view confounds height and range.
  With `views == 1`, a height guess can bias both the inferred height and
  the position along the camera ray. A disagreement note means geometry can
  still be uncertain with multiple views. Measure again from a view looking
  down while the head camera sees the side.
- Start with a coarse reading and look from a reachable pose above it. For a
  low target use a downward pose near `top_z + 0.08`. A farther or taller
  target can call for a tilted pose around 45–60 degrees at a reachable height
  above its observed top. Re-observe the destination before lowering as well.
- Each wrist camera initially sees the table ahead of its own arm. Near-edge
  regions and objects directly under a gripper can be occluded. Move the arm
  clear or change the viewing angle when readings disagree. A multi-view
  height estimate can be reused for the same prompt within the episode when
  later views are weaker. A change in object pose or support warrants a fresh
  multi-view reading before acting on the height again.
- A mask score measures agreement with a description. Independently check the
  image, centroid, and silhouette to identify the instance. Different prompts
  can return the same mask. Supports above the table, enclosed objects, and
  held objects can invalidate the table-based geometry used by `locate`.
- `segment` provides a mask and `back_project(row, col, camera)` estimates a
  point along that pixel's ray. Inspect its reported surface and geometry.
  `robo.image(camera)` returns an RGB array. Refresh sightings after motion
  or contact before using them for precision actions.

## Action budget and grasp recovery

- The episode has a finite unknown native-action horizon. Watch the per-cell
  `[pace: +Δ steps (total N), cell k/M]` counter, use `path="joint"` for clear
  high-altitude transit/withdrawal, and avoid redundant `look_from` detours or
  perfectionist micro-adjustments once the requested goal is visibly satisfied.
- If closing on a thin or compact part yields `holding=False` or slips twice at
  a similar pose, do not repeat the same pinch; inspect from a close wrist
  view, re-check support height, or change jaw heading, pitch, or arm.
- Complete any required `robo.home(...)` promptly and call `finish` before
  `truncated` closes the action port.

## Verify and recover

Check the object, support, required orientation, and requested arm and gripper
states from current observations. Tool results describe their own operation.
If a phase fails, identify what changed and choose a different reachable pose,
view, or grasp. Recover in place within the remaining episode budget and report
unresolved observations honestly.
