# Mapping a room while walking

Walk through a room with a depth camera, and a floor map grows as you go. Virtual robots drive on the part that is known, and follow into new space as it is found. [Back to the overview](../README.md).

![A phone's walk through a rendered flat: the map grows, and four robots follow into the second room](v3-mapping.gif)

**Tested on a rendered flat only.** The depth pictures come from a renderer whose noise is a guess at how a phone's LiDAR behaves. No real recording has been through it yet.

## How it works

1. **Points.** Each depth pixel becomes a point in the room, using the position the phone reports for that picture. Uncertain readings, and anything beyond 4 m, are dropped.
2. **Floor.** The lowest large flat surface is the floor. Its height is followed during the walk, because the phone's idea of height creeps.
3. **Sorting.** A point is floor, something in the way, or higher than the robot (30 cm by default), which doesn't matter: robots drive under tables. Points below the floor are stairs or a ledge, and count as in the way.
4. **Evidence.** It is collected in 5 cm squares. Seeing something counts up, seeing bare floor there counts down, so a person who walked past fades again.
5. **Cells.** A 25 cm cell is free only if the floor was seen in every one of its squares and nothing stands in any. Cells nobody has looked at are "unknown", which robots never enter.

The result is the same kind of snapshot the camera above the table gives, so the planner, the engine and its safety rules are used as they are.

## How right is the map?

A 25 m walk through an 8 × 6 m flat with two rooms and furniture, compared with the true floor plan. Mean of three walks, with 554 free cells and 191 that have something in them (`scripts/measure_mapping.py`):

| Walk | Called free, but something is there | Called blocked, but free | Free floor found |
|---|---|---|---|
| Exact depth and position | 0 | 42 | 90 % |
| Depth noise 1 % | 0 | 47 | 87 % |
| Depth noise 2 % | 0 | 50 | 59 % |
| 1 %, and a person walking ahead | 0 | 47 | 87 % |
| 1 %, and height creeping 5 mm per m | 0 | 47 | 87 % |
| 1 %, and distances 4 % too long | **8** | 44 | 88 % |
| 1 %, and heading bending 0.1° per m | **6** | 41 | 87 % |
| 1 %, and heading bending 0.3° per m | **25** | 76 | 81 % |

- **Noise is handled:** it costs free floor, not safety.
- **Drift is not.** When the phone is wrong about where it is, the map is wrong too, and nothing corrects it yet. A scale error of 3–5 % has been [reported for recent iPhones](https://developer.apple.com/forums/thread/833040) by a developer, unconfirmed, so this matters.
- The cells called blocked although they are free are mostly along walls, where a cell is only just touched.

## Try it

```bash
python scripts/map_room.py --rendered --window
```

## With an iPhone

This needs a model with LiDAR: a Pro from the 12 Pro onwards. **Not yet tried with a real one.** The file format and axes were taken from the app's own documentation and source code.

1. Install [Stray Scanner](https://apps.apple.com/app/id1557051662). It is free, and records depth and position to files.
2. Hold the phone upright at chest height, tilted down so that it sees the floor 1 to 3 m ahead. Start recording.
3. Walk slowly, about half a normal pace, and sweep the phone from side to side. Look into corners and behind furniture. End where you began. One or two minutes is enough for a room.
4. Copy the recording's folder (the one with `odometry.csv` in it) to this folder's `recordings/`. Git ignores it.
5. Make the map:

```bash
python scripts/map_room.py recordings/NAME --window --save recordings/room.png
```

It prints how much floor it found, and the command that opens your room in the simulator.

**A recording shows the inside of your home**, including the colour video `rgb.mp4`. The mapper only takes the picture size from the video, so you can delete it before copying.

## Known limits

- **Drift** isn't corrected (see above).
- **Glass and mirrors:** LiDAR looks through glass and into mirrors, so they can be missing from the map, or show a room that isn't there.
- **Low things:** anything under about 5 cm counts as floor, such as cables and rugs.
- **Hidden floor** stays unknown until someone looks at it, also behind and under furniture.
- **The map has a fixed largest size** (16 × 16 m by default, `--size` changes it). The command says so when the room goes on beyond it.
- **The grid follows the phone**, not the walls: start facing along a wall, or the walls will look like stairs.
