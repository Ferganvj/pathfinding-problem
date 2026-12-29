# Running everything

All scripts and options. [Back to the overview](../README.md).

From the `v3-live-replanning` folder, with the repository's venv active:

```bash
pip install -r requirements-dev.txt
```

`requirements.txt` lists what v3 itself needs (pygame, numpy, OpenCV without its GUI, Pillow); the dev file adds the test tools.

```bash
python -m pytest tests
```

The tests include two sets of 1,000 random event sequences, so the full run takes 10 to 20 minutes. For a quicker run with 100 each, set `V3_QUICK=1`.

```bash
python scripts/simulator.py
```

Opens the simulator. Options: `--robots 8`, `--rows`, `--cols`, `--seed`, `--person` (start with the person walking), `--no-predict` and `--margin` (see [moving obstacles](engine.md#moving-obstacles-m5b)), `--budget-ms` (planning budget per replan) and `--in-process` (plan in the window's own process, to compare frame times).

| Input | Action |
|---|---|
| Left-drag on empty floor | Draw walls |
| Right-drag | Erase walls |
| Drag a robot or a goal | Move it |
| `Space` | Pause or resume |
| `S` | One step while paused |
| `P` | Person on or off |
| `R` | Restart the same layout |
| `N` | New layout |
| `K`, `E`, `F` | Switch the commit cut, eager planning and prediction ([what they do](engine.md)) |
| `Esc` | Quit |

```bash
python scripts/replay.py --synthetic
```

Runs the rendered session through perception and the engine, and prints the time each stage takes.

```bash
python scripts/live.py --virtual
```

The live window on the virtual table (no camera needed). `--realism indoor|phone|harsh` makes the rendered camera look more like real footage. With a calibrated camera: `python scripts/live.py --device 0 --camera camera.json`; a phone running an IP-camera app works too, with its stream URL as `--device`. `--cut shared --no-eager` starts in the M2b replanning mode. `python scripts/measure_latency.py --device 0` measures the camera's own delay. For a real clip: `python scripts/replay.py clip.avi --camera camera.json --reference reference.png --robots "0,4>11,4; 5,0>5,7"`.

**With an iPhone as the camera:** [iphone.md](iphone.md) goes through it step by step.

```bash
python scripts/calibrate.py sheets --out sheets.pdf
```

Setting up a real rig: `sheets` writes an A4 PDF with everything to print, `photos` takes calibration photos from a stream, `check` says whether the rig is ready (`board` and `markers` write the sheets as images), `camera --images photos/` calibrates the lens, `table` writes the table spec to edit, and `reference clip/ --camera camera.json` takes the empty-table photo. `python scripts/record_session.py --device 0` records a session.

```bash
python scripts/fetch_movingai.py
```

```bash
python scripts/benchmark.py
```

`fetch_movingai.py` downloads four maps from the [MovingAI MAPF benchmark](https://movingai.com/benchmarks/mapf/index.html) (Stern et al. 2019) into `data/`, which git ignores, and checks each file against a pinned SHA-256. Without them, the benchmark runs the random layouts only.

```bash
python scripts/robots_demo.py                    # simulated robots through a series of failures
python scripts/train_floor.py                    # render the data, train the floor model, score it (about 7 minutes)
python scripts/improve_demo.py                   # one full turn of the self-improvement loop (about 4 minutes)
```

```bash
python scripts/map_room.py --rendered --window   # map a rendered flat while walking through it
python scripts/map_room.py recordings/NAME --window --save recordings/room.png    # the same from an iPhone recording
python scripts/augment.py recordings/NAME        # draw the robots into the recording's own video (needs ffmpeg)
python scripts/augment.py --rendered street      # the same without a phone
```

Both take `--outdoors` for a street and `--robots`. `map_room.py` also has `--cell` and `--robot-height` in metres. `augment.py` has `--hide` for layers, `--start` and `--seconds` for a part of the video, and `--size`, `--fps` and `--seed`. See [Mapping a room](mapping.md).

`measure_mapping.py`, `measure_crossings.py`, `measure_hand.py`, `measure_reroute.py` and `realism_report.py` in `scripts/` reproduce the tables in these documents. The `record_*.py` scripts, apart from `record_session.py`, re-record the pictures. `view_record.py run.json` steps through a recorded engine run, for debugging.
