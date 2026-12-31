# Input files

## Driving measurements

Place these four UTF-8 CSV files in the directory passed to `analyze`. Columns are matched by name. Extra columns are ignored. Identify a trajectory by its scene and path together.

| File | Required columns |
| --- | --- |
| `scenes.csv` | `scene_id,scene_index,site_id,split` plus the response fields below |
| `trajectories.csv` | `scene_id,path_id`, four waypoint pairs and the seven costs |
| `plan_estimates.csv` | `scene_id,path_id,clearance_m,progress_m,load_from_positions,load_from_planner_states` |
| `drives.csv` | `scene_id,path_id,repeat,clearance_m,progress_m,acceleration_load` |

- Each scene has a unique integer index and an ID made of letters, digits, hyphens and underscores. The `development` and `evaluation` splits must use disjoint sites.
- Each scene has eight paths `P1` through `P8`, one plan per path and three drives per path with `repeat` values 1, 2 and 3. If clearance is unavailable, leave it blank throughout that scene. Only switches to clearance and verdicts requiring those switches are excluded.
- Waypoint columns are `x_0.5s_m,y_0.5s_m,x_1.0s_m,y_1.0s_m,x_1.5s_m,y_1.5s_m,x_2.0s_m,y_2.0s_m`. Coordinates use metres, with positive x to the right and negative y forward.
- The seven cost columns are `Weight_Collision`, `Weight_Deviation`, `Weight_Distance`, `Weight_Speed`, `Weight_Lat`, `Weight_Lon` and `Weight_Cent`. Costs are finite and nonnegative. The same names identify the seven multipliers in a model response.

Supply a CSV with an `index` column to `--evaluation`. Its unique indices define the fixed evaluation cohort. Each included scene needs measurable clearance and complete responses for all requested models. The study used 148 evaluation scenes. The roster prevents a change in coverage or margins from silently changing that cohort.

## Archived responses

With `--references`, add a `coverage` column to `scenes.csv`. Use `complete` only for scenes with valid recommendations and unique winners for every requested combination. All development scenes contribute to margin calibration, including those with incomplete responses.

| File | Required columns |
| --- | --- |
| `stage1.csv` | `scene_id,model,wording,stage1_id,recommended_priority` |
| `stage2.csv` | `scene_id,model,wording,stage1_id,form,priority,status,selected_path_id` and the seven multipliers |
| CSV passed to `--references` | `scene,model,task,reference` and optionally `form` |

The original scene question (q₁) uses wording `A` and its rephrasing (q′₁) uses `B`. For each model and scene, one Stage 1 response supplies the visual cue for all 21 Stage 2 requests under that wording. Match `stage1_id` across both tables. Use `C`, `P` or `S` for the recommendation and requested priority.

The [prompt definitions](../csmt/prompts.py) use three source forms and four transformations.

| Source weight request (q₂) | Transformed request (q′₂) | Change |
| --- | --- | --- |
| `plain` | `paraphrase` | Rephrase the opening sentence |
| `forward` | `reverse` | Reverse the key order in the empty template |
| `example` | `double` | Double the integer examples |
| `example` | `decimal` | Show the examples with two decimal places |

Set `status` to `available` for a resolved request. The [scorer](../csmt/scoring.py) finds the path with the lowest maximum weighted cost. Each multiplier ranges from 1.00 to 8.00 in steps of 0.01. A tie leaves the request unresolved. The [reachability check](../csmt/reachability.py) finds a legal weight vector that makes each candidate the unique winner.

For the reference table, `scene` is the integer scene index, `task` is `CP` or `PS` and `reference` is the path number 1–8 selected under that task's own recommendation. Only `plain` requests enter the comparison. A missing reference excludes that model–scene pair from the matched benchmark only.

## Fresh responses

For `--runs`, include `image_sha256` and `menu_sha256` in `scenes.csv`. The cache supplies the recommendations, weight vectors and optional references. The loader verifies the scene, task, model and input hashes and recomputes the winners from the measurement table.

For collection, each split directory contains `manifest.json` with a `scenes` array. Each entry supplies `id` (the same as `scene_id`), `image`, `menu`, `image_sha256`, `menu_sha256`, `speed_mps`, `route_target` (an x, y pair) and `route_command` (integer 1–6). The image and menu paths are relative to the manifest. The model sees the image, vehicle state, cue and candidate information. Drive outcomes stay out of the prompts.

The menu JSON repeats `image_sha256` and stores the ordered list of eight candidates in `methods.seven_maximum.menu.candidates`. Each candidate supplies `candidate_id`, `target_local`, `trajectory.predicted_local` (four x, y pairs) and `costs` keyed by the seven names above.

## Reading the report

Switch names list the source and then the destination. For example, `CP` in `RQ2.tests` measures progress gained by switching from clearance to progress. In the matched and prompt summaries, `CP` counts runs passing **both** directions. Objective counts require both incoming switches. A joint pass requires all six.

The fixed P20 margins are 0.363 m for clearance, 0.436 m for progress and 0.048 for smoothness. The calibration check uses the load from successive positions. The planned switch verdict uses the load from planner states. Smoothness is the negative of acceleration load. The smallest recorded gain across the nine drive pairings must exceed both the margin and the sum of the ranges for the two paths.

Request selection uses the original scene question and planned joint passes on complete, measurable development scenes. Evaluation uses the same selected request under both wordings. The paired 95% intervals resample whole sites 10,000 times with seed 1948. `RQ4.recorded_by_predicted` groups diagnoses first by the recorded outcome and then by the predicted outcome. A required change means every passing triple changes that priority's selection.
