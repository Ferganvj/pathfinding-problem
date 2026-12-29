# Mapping a room while walking

Walk through a room with a depth camera, and a floor map grows as you go. Virtual robots drive on the part that is known, and follow into new space as it is found. [Back to the overview](../README.md).

![A phone's walk through a rendered flat: the map grows, and four robots follow into the second room](v3-mapping.gif)

**Tested on a rendered flat and a rendered street only.** The depth pictures come from a renderer whose noise is a guess at how a phone's LiDAR behaves. No real recording has been through it yet.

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

## Robots in your video

`augment.py` draws the virtual robots into the video of a recorded walk. They drive on the map made from that same recording, up to that moment.

![Three pictures from rendered walks: robots, their routes and the known floor drawn into a flat and a street](v3-augment.jpg)

*Rendered walks, not real recordings.* Green squares are floor the robots may use, the amber band is what stops them, and the small map shows the phone and the robots from above.

```bash
python scripts/augment.py recordings/NAME              # writes recordings/NAME-robots.mp4
python scripts/augment.py recordings/NAME --outdoors   # for a street
python scripts/augment.py --rendered street --out demo.mp4
```

- A robot disappears behind anything the phone's depth picture shows as nearer.
- `--hide map,inset` leaves layers out: `robots`, `routes`, `map`, `inset` and `caption`. `--seed` gives other goals, `--robots` 1 to 8.
- The caption says whether the scene is real or rendered.
- It needs ffmpeg and the recording's `rgb.mp4`, and takes about ten times as long as the video lasts at full iPhone resolution. `--seconds 10` makes a short trial first.

## Outdoors

`--outdoors` (for `map_room.py` and `augment.py`) changes three things. The ground may slope, up to 15 %. A step down of more than 6 cm counts as a drop, so a road beside a pavement is off limits. Only readings within 3 m are used.

On a rendered 24 m pavement with a 12 cm kerb, a house front, lamp posts and parked cars, with 2 % depth noise. Mean of three walks, with 927 free cells, 208 that have something in them, and 672 road cells checked (`scripts/measure_mapping.py --street`):

| Slope | Settings | Called free, but something is there | Road cells called free | Free floor found |
|---|---|---|---|---|
| Level | outdoor | 0 | 0 | 41 % |
| 5 % | outdoor | 0 | 0 | 40 % |
| 8 % | outdoor | 0 | 0 | 36 % |
| Level | indoor | **21** | **1** | 50 % |
| 5 % | indoor | **213** | **144** | 54 % |
| 8 % | indoor | **237** | **180** | 19 % |

The outdoor settings find less free floor, because they trust only what is near. **Sunlight isn't modelled:** a phone's LiDAR reaches about [5 m](https://www.nature.com/articles/s41598-021-01763-9), and bright sun may shorten that. Shade or an overcast day is the safer first try.

## With an iPhone

This needs a model with LiDAR: a Pro from the 12 Pro onwards. **Not yet tried with a real one.** The file format and axes were taken from the app's own documentation and source code.

1. Install [Stray Scanner](https://apps.apple.com/app/id1557051662). It is free, and records depth, position and video to files.
2. Hold the phone upright at chest height, tilted down so that it sees the floor 1 to 3 m ahead. Start recording.
3. Walk slowly, about half a normal pace, and sweep the phone from side to side. Look into corners and behind furniture. End where you began. One or two minutes is enough for a room.
4. Copy the recording's folder (the one with `odometry.csv` in it) to this folder's `recordings/`. Git ignores it.
5. Make the map:

```bash
python scripts/map_room.py recordings/NAME --window --save recordings/room.png
```

It prints how much floor it found, and the command that opens your room in the simulator.

**A recording shows the inside of your home**, including the colour video `rgb.mp4`. The map doesn't need the video, but drawing robots into it does, so keep it if you want that.

**On a street** it also shows passers-by and number plates. Keep those recordings to yourself, or blur them before sharing. Watch the traffic, not the screen.

### Which app?

Compared in December 2026, from their store pages, documentation and source code. Only Stray Scanner's files can be read here so far.

| App | Cost | Colour | Position | Good for |
|---|---|---|---|---|
| **[Stray Scanner](https://apps.apple.com/app/id1557051662)** | free | full video | the phone's own, may drift | Map and robots in the video. **Start here.** |
| **[RTAB-Map](https://apps.apple.com/app/id1564774365)** | free, open source | pictures | corrected when you return to a place | Long corridors, if drift turns out to be a problem. |
| **[Record3D](https://apps.apple.com/app/id1477716895)** | trial, then paid | video | the phone's own | Live over USB, for a later step. |
| **[Polycam](https://apps.apple.com/app/id1532482376)** | free and paid plans | selected pictures | corrected | Nicer 3D models. [Raw data](https://github.com/PolyCam/polyform) needs its developer mode, switched on before the scan. |

## Known limits

- **Drift** isn't corrected (see above).
- **Glass and mirrors:** LiDAR looks through glass and into mirrors, so they can be missing from the map, or show a room that isn't there.
- **Low things:** anything under about 5 cm counts as floor, such as cables, rugs and lowered kerbs.
- **Hidden floor** stays unknown until someone looks at it, also behind and under furniture.
- **The map covers the walk plus 4.5 m on every side.**
- **Slopes and kerbs** need `--outdoors`. Stairs and ramps that change along the way aren't handled.
- **The grid follows the phone**, not the walls: start facing along a wall, or the walls will look like stairs.
