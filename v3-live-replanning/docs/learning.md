# Learning

A small model that tells floor from objects, and the loop that improves it while the system runs. [Back to the overview](../README.md).

## The floor model (M7a)

Code: [learn/](../learn/). A small model answers one question for every 10 mm of the table: is this floor? It is trained on frames from the virtual table, which come with exact labels. It hasn't seen real footage yet.

- **The model** ([learn/model.py](../learn/model.py)): five small neural networks that vote, written in numpy. It trains in under a minute on a laptop CPU. It looks at how each tile differs from the empty-table photo in brightness, colour and *pattern*: a shadow dims the table's printed lines and grain, an object hides them.
- **Empty-table check** ([learn/anomaly.py](../learn/anomaly.py)): learns what this table normally looks like when the reference photo is taken, under made-up shadows too, without any labels. The model gets its score as an input, which is how it adapts to a new table. It also has a veto.
- **Combination rule** ([learn/combine.py](../learn/combine.py)). A cell is occupied if either the classical pipeline or the model says so, and UNKNOWN if the model suspects something. The model may overrule a classical "occupied" only if all five networks put the chance of an object below 10 % for every tile, the cell passes the empty-table check, no robot has just lost its marker beside it, and the cell isn't being freed right beside a robot. The time filter then still wants 10 such frames in a row.
- **Conformal risk control** on held-out sessions can lower that 10 % further. It bounds the expected share of occupied cells cleared (2 %) for one model on tables like the calibration ones, not for every table.

Single frames, on 163 sealed sessions that neither training nor tuning has seen. Each has its own table top, camera position and light (`python scripts/train_floor.py --report`):

| Scenes | Occupied cells missed, classical → with model | Empty cells blocked, classical → with model |
|---|---|---|
| **All** (95 % interval) | **4.6 %** (3.9–5.2) → **1.0 %** (0.7–1.3) | **7.5 %** (6.8–8.2) → **6.1 %** (5.5–6.7) |
| Boxes right beside robots | 3.0 % → 0.9 % | 10.7 % → 8.8 % |
| Boxes close to the table's colour | 12.2 % → 2.0 % | 8.7 % → 7.5 % |
| Grey boxes | 3.4 % → 0.8 % | 7.3 % → 5.3 % |
| Shadows | 4.8 % → 1.1 % | 8.3 % → 6.6 % |
| Drifting light | 7.7 % → 2.7 % | 2.0 % → 2.0 % |
| Phone stream | 4.8 % → 1.4 % | 7.9 % → 6.8 % |
| Harsh light | 3.1 % → 1.2 % | 12.0 % → 10.6 % |
| Object colours and sizes never trained on | 0 % → 0 % | 8.7 % → 7.1 % |
| Wooden tables, never trained on | 3.2 % → 0.2 % | 7.6 % → 4.5 % |

The remaining misses are real objects, not just slivers: the typical one covers 40 % of its cell. Most have nearly the table's own colour. Colour alone can't find those, and without a shadow (the drifting-light scenes have none) nothing gives them away.

Through the whole pipeline, on the scripted 190-frame session (`python scripts/realism_report.py --settings all model`), no obstacle was missed under any effect or box colour, with or without the model. False blocks with cardboard boxes went from 1308 to 636 with shadows, from 1375 to 997 with the phone preset and from 2211 to 1778 with the harsh one. The model adds 10 to 20 ms per frame, depending on the machine. `M` switches the model in the live window.

*Found by an independent review,* and fixed: a grey box beside a robot could be taken for the robot's shadow and reported free. The scoring skipped exactly those places, so it didn't show. An earlier version of this page therefore claimed far better numbers (0.12 % missed); they also held for one table and one camera position only. The table above counts boxes beside robots and varies the table.

## The model improves itself (M8)

Code: [learn/improve.py](../learn/improve.py). The live window does this by default (`--no-improve` turns it off):

1. **Collect.** It saves the frames where the model overruled the classical view or wasn't sure, plus a few random ones, but not the same scene twice.
2. **Label**, with evidence the model had no part in ([learn/collect.py](../learn/collect.py)). Learning from its own answers would only make it surer of its mistakes. On the virtual table the renderer knows the truth. With a real camera, accepted evidence is: a person's middle click ("the map is wrong here"), a new empty-table photo, table a real robot has just driven off, and colours no shadow could cause.
3. **Retrain** after 60 new cases, in a low-priority background process, on the starting data plus the cases collected so far. The new model is tuned to miss no more than the live one.
4. **Gate** ([learn/gate.py](../learn/gate.py)). On freshly rendered test sessions it must be significantly better at something, by at least 3 %, and not worse on any kind of scene beyond a few cells of chance. It may not miss more than the very first model either, so small losses can't add up. The scripted sessions must be flawless.
5. **Trial.** It watches along for 300 frames without having a say, and fails if it keeps clearing a cell known to hold an object.
6. **Live,** and watched for another 900 frames. It is taken back at once if it fails the same check.

**On the virtual table all six steps are automatic. With a real camera, step 5 waits for a person** (press `U`). Nothing there knows the truth: the evidence says little about grey or pale objects, so the trial couldn't notice a model that clears them, and the gate's scenes are rendered. A test set labelled by hand would change that.

`python scripts/improve_demo.py` shows one full turn, starting from a model that has never seen a shadow or a phone-like stream. After two minutes of use (120 saved cases) it had replaced itself. The gain was small: on sealed sessions, false blocks went from 7.5 % to 7.2 %, and misses stayed the same within noise (2.0 % and 2.1 %). A deliberately damaged model was refused.

What none of this changes: the shield, the time filter and the combination rule work the same whichever model is live.
