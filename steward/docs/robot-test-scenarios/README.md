# Robot test scenarios

English | [中文](README.zh.md)

## Run a test scenario

From `steward/`, with the Steward environment and Ego Harness set up, start a scenario by its ID. The World builds the scenario on first load. Open the console URL printed by the command. The console lists all 34 built-in scenarios, including the 21 robot tests below.

```sh
steward up --scenario test-pack-through-gate --seed 17
```

Use the same seed, body, and perception phase to compare runs. All tests use Steward Bot. Occluded search and the inspection route use `phase1` RGB-D with masks. The other tests use `phase0`. Loading an older copy of an active built-in test refreshes its task and scoring while keeping the old scene file. The catalog excludes retired test IDs while retaining their saved files.

Each new episode with automatic dispatch uses the current built-in task. The task states the deliverables, mandatory order, and constraints. The robot chooses viewpoints, paths, and skills. [Task definitions](../../src/steward/authoring/robot_tests.py)

## Training, validation, and test splits

The [version 1 split manifest](scene-splits.v1.json) assigns each of the 34 built-in scenarios to exactly one split. All seeds, renders, and trajectories for a scenario follow its ID. The four lab rack tasks share a rack model across splits. They measure transfer to new operations in a familiar layout. Basic room shells and individual props also recur across splits.

| Split | Scenarios | Use |
| --- | ---: | --- |
| Training | 23 | Build skills and recovery strategies, including lab rack order picking, multi-height transfer, and order correction. |
| Validation | 8 | Tune prompts and policies on deep-bin retrieval, sealed-packet retrieval, fragile clutter, table cleanup, and four other scored tasks. |
| Test | 3 | Evaluate a frozen configuration on rack sliding-load handling, carrying around staggered counters, and hidden-object search. |

The validation and test splits use the same automatic scoring. Keep the test trajectories, expected terminal renders, and per-check scoring details out of training and tuning. Report the three test scenarios individually.

## Scene previews

The [training](previews/train.jpg), [validation](previews/validation.jpg), and [test](previews/test.jpg) figures show all 21 new scenes. Each row shows the initial state on the left and a state accepted by the automatic scorer on the right. The expected states are rendered from the scoring fixtures.

## Run a batch

With the same environment as `steward up`, run all 26 training and test scenes with up to four scene processes active concurrently. Each process starts its own World and Ego Runtime and dispatches the scene's original task once.

```sh
steward batch --workers 4
```

Use `--manifest` to read a version 1 JSON file from an absolute path or a path relative to the current directory. A custom manifest can list a subset of built-in scene IDs, each at most once. The default selection is `train test`. For a file with only a `test` array, pass `--splits test`.

```sh
steward batch --manifest docs/robot-test-scenarios/scene-splits.v1.json --splits test --workers 4 --dry-run
```

Use `--splits validation` to run validation, `--dry-run` to print the scene list without launching processes, `--seed` to set the World seed, and `--timeout-s` to set the wall-clock limit per scene. The defaults are seed 17 and 900 seconds. `--robot-harness` selects the source Ego profile and starting capability library. Each scene uses fresh sessions, its own capability copy, and ports assigned by the OS.

The command prints the path to `var/steward/batches/<run>/summary.json` under the default data root. Each scene directory contains `run.log` and `result.json`, with the World score when available. A legacy scene without a scorer reports `unscored`, and Merom House reports `no-task`. Scoring failures are recorded per scene. Launch errors and timeouts also make the batch exit with code 1 after collecting the other results. Ctrl+C stops the workers, saves the partial summary, and exits with code 130.

## Acceptance criteria

All 21 tests score automatically. On the World control server, `GET /wca/goal` reports `goal.complete`, `goal.failed`, and the status of each check. A pass requires the milestones in order and 0.25 seconds of simulated time with all final conditions met. Breaking a continuous constraint or editing the world invalidates the episode. Reset the episode to start scoring again.

| Scenario ID | Main capability | Checks |
| --- | --- | --- |
| `test-size-select` | Compare size without color cues | Medium white bowl is centered on the plate. The other two bowls stay in place. |
| `test-occluded-search` | Find a hidden target among distractors in RGB-D | The primary camera sees the black mug before grasping. The mug reaches the plate, the two other mugs stay in place, and the robot and mug avoid both counters. |
| `test-protected-glass` | Reach through fragile clutter | The mug reaches the plate. All four stemmed glasses stay in place without contact from the robot or mug. |
| `test-handle-heading` | Grasp with a specified heading | The base is within 20° of its starting heading at the instant of grasp. The mug ends on the plate with its handle within 15° of the blue bowl's direction. |
| `test-drawer-retrieval` | Retrieve from articulated storage | Robot opens the drawer, grasps the bowl, and places it on the plate while the drawer remains open. It then closes the drawer. |
| `test-obstacle-detour` | Plan a route through staggered obstacles while carrying | Robot crosses the three counter positions in order while holding the bowl. Neither the robot nor the bowl contacts a counter. The bowl ends on the destination plate. |
| `test-buffer-swap` | Plan an ordered swap with a staging spot | Robot stages red on the spare plate before grasping blue. It places blue on red's original plate while red is still on the spare plate, then moves red to blue's original plate. All three plates stay in place. |
| `test-dispatch-round` | Ordered dispatch circuit | Move four items between three stations in the specified order. Preserve the station markers and plates, then return to the start. |
| `test-locker-exchange` | Swap stock between two drawers | Stage both bowls on the shared table. Close the near drawer before opening the far drawer, stock and close the far drawer, then reopen, stock, and close the near drawer. |
| `test-pack-through-gate` | Load, transit, unload, and return | Load both bowls, carry the tray past the north side of the checkpoint, and keep both bowls inside until delivery. Sort them onto separate plates and return the empty tray. |
| `test-height-sort` | Stage and forward items at three heights | Lift the floor mug onto the high counter's plate, deliver the red mug from the low table, forward the staged mug, and stock the low table with the blue bowl. Park at the start. |
| `test-mixed-order-repair` | Correct a partially fulfilled order | Return the incorrect red mug before bringing the blue bowl and orienting the black mug. Keep the correctly placed green bowl undisturbed, then return to the start. |
| `test-inspect-and-file` | Two-sided inspection before filing | Present both cards back-side-up at the inspection station in order, then file both colored-side-up at the archive station. |
| `test-pack-two-kits` | Match and dispatch two kits | Match each mug with the other color's bowl. Deliver the first loaded tray to the high counter before starting the second kit. Deliver the second loaded tray to the low table. |
| `test-inspection-route` | RGB-D patrol and recovery | Approach four stations and put each required marker into the primary camera's view in order. Then retrieve the misplaced mug, deliver it, and park at the start. |
| `test-table-cleanup` | Clear obstructions, wipe stains, and restore the table | Stage the mug, use the held cloth to wipe all four marks, then return the cloth and mug in order. Keep the glass upright and in place without contact. |
| `test-covered-stock-replenishment` | Dispatch stock, restock from a drawer, and reseal | Rest the lid anywhere on the green table until the drawer closes, deliver the red bowl to the center of the red plate, open the drawer, place the green bowl in the vacated slot, close the drawer, and replace the lid. Keep the blue bowl in place throughout. |
| `test-lab-rack-picking` | Pick two parts from a lab rack in order | Deliver the orange block into the red-marked bin before grasping the circuit board. Place the board on the blue-marked plate and return to the starting pose. |
| `test-lab-rack-sealed-packet` | Inspect and transfer a sealed packet from a rack | See the packet from the front of the left bin, grasp it, place it flat along the long side of the receiving tray, and return to the starting pose. |
| `test-lab-rack-deep-retrieval` | Clear an occluder and retrieve a part from a deep bin | Stage the cover, observe and deliver the circuit board, then restore the cover. Keep the red seal in place without contact. |
| `test-lab-rack-sliding-load` | Control a movable load inside a held carton | Shift the independent metal insert to the unmarked end while holding the closed carton. Deliver it flat in the required direction with the insert still at that end. |

For table cleanup, predict `wipe` with `on` set to the table and `offset` and `endOffset` set to the stroke endpoints in table-local meters. The simulation models the folded cloth as a rigid pad. A stain clears after the held cloth sweeps across it close to the tabletop.

The lab rack tests reuse the rack, nine bins, and stock geometry from `assets.zip` (`scene.xml`) and the packet surface, carton, and receiving tray geometry from `fine_bag.xml`. Steward simulates the sealed packet as one rigid item with the source surface mesh. The sliding load test uses the carton and independent 0.8 kg insert from `loaded_case.xml`. Background stock stays fixed in the bins. [Rack geometry](../../src/steward/assets/lab_rack/rack.xml) · [Packet mesh](../../src/steward/assets/lab_rack/packet.obj)
