# Task: well plate round trip

Take the top well plate from the plate hotel, put it into the imaging device, close the
device, open it again, and put the plate back in the hotel.

## Scene (as in the demonstrations; positions vary by a few centimetres and degrees)
- **Plate hotel**: black rack with three shelves at the back left of the bench (overhead view:
  top left). The plate to handle is on the top shelf.
- **Imaging device**: black box with a white tray and a blue lid on the right side of the bench.
- The left arm serves the hotel; the right arm serves the imaging device.

## How the human did it (39 demonstrations, about 45 s each)
The plate is never held by both grippers at once; each transfer is sequential.

| # | Step | Keyframe(s) | Recorded motion |
|---|------|-------------|-----------------|
| 1 | Left arm reaches into the top hotel shelf and grasps the plate. | `hotel_grasp` (approach: `hotel_grasp_approach`) | `home__to__hotel_grasp` |
| 2 | Left arm pulls the plate out and sets it upright between the **open** right gripper's jaws, then opens and backs off. | `transfer_left_release` | `hotel_grasp__to__transfer_left_release` |
| 3 | Right gripper grasps the plate (it stalls on the plate). | `transfer_right_grasp` | `transfer_left_release__to__transfer_right_grasp` |
| 4 | Right arm lowers the plate into the device's tray and opens. | `device_release` (approach: `device_release_approach`) | `transfer_right_grasp__to__device_release` |
| 5 | Right arm closes the lid, then opens it again (closed-jaw pushes and a lid grasp). | between `device_release` and `retrieve_right_grasp` | `device_release__to__retrieve_right_grasp` |
| 6 | Right arm grasps the plate in the tray and lifts it out. | `retrieve_right_grasp` | |
| 7 | Right arm puts the plate down on the bench between the arms and opens. | `table_right_release` | `retrieve_right_grasp__to__table_right_release` |
| 8 | Left arm grasps the plate from the bench. | `return_left_grasp` (approach: `return_left_grasp_approach`) | `table_right_release__to__return_left_grasp` |
| 9 | Left arm slides the plate back onto the top hotel shelf and opens. | `hotel_release` (approach: `hotel_release_approach`) | `return_left_grasp__to__hotel_release` |
| 10 | Both arms return home. | `end` / `home` | `hotel_release__to__end` |

## Suggested approach
- Start with `observe`, `list_poses` and `show_reference("hotel_grasp")`; compare the scene with
  the reference to judge whether the hotel and device are where they were in the demo.
- For each step: go to the approach pose, compare wrist and overhead images with the reference
  for that keyframe, correct with small nudges, then grasp/release, then verify.
- Recorded motions are a shortcut when the scene matches the reference closely. Play them at
  reduced speed (0.5) and observe after each one. If the scene differs, do the step with poses
  and nudges instead.
- After every grasp, confirm that the gripper result says it is holding something and that the
  wrist camera shows the plate between the jaws. After every release, confirm the plate stayed
  where it should be.
- Report progress after each step. When done, return both arms to `home` and summarise.
