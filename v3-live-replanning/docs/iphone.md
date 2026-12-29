# Using an iPhone as the camera

This is about a phone fixed above a table. To carry it through a room or along a street instead, see [Mapping a room while walking](mapping.md): that needs no printing or taping, only a Pro model with LiDAR.

The robots stay virtual: they drive on the map in the window, and plan around whatever your phone sees on a real table. Allow about an hour the first time, most of it printing and taping.

**Not yet tried with a real phone.** The tools are tested against a fake one (a video stream of the rendered table over the network). If a step doesn't work, that is worth knowing: note what it printed.

## What you need

- An iPhone, and something that holds it about 75–80 cm above a table, looking straight down: a tripod with an arm, a shelf edge, a stack of books with a ruler. It must not wobble.
- A table with at least 75 × 55 cm free, matt and light if possible. A plain sheet of paper or card works well.
- A printer, scissors, tape, a ruler, and something flat and stiff (a book, thick card).
- A few boxes, 3 to 10 cm. Include one close to the table's colour: that is the hard case.
- Phone and computer on the same Wi-Fi.

## 1. An app that streams

Any app that sends the camera as RTSP or MJPEG over your own network will do. What matters most is that it can **lock focus, exposure and white balance**: a camera that adjusts itself looks like a table that changes.

- [iRTSP](https://apps.apple.com/app/id6789029918) lists all three locks, and needs iOS 17 or later. It costs money; check the price in your store.
- [IP Camera Lite](https://apps.apple.com/app/id1013455241) has a free version with RTSP and HTTP. Its description doesn't mention an exposure lock, and some reviews report delays of more than a second.

(From their App Store pages in December 2026; not tried.)

Set it to **landscape**, **1280 × 720**, the ordinary **1×** lens, and 25 or 30 pictures per second. Choose MJPEG if it offers both, since it usually has less delay. If it has a password setting, change it from the default. Keep the phone plugged in and stop the screen from locking.

The app shows an address, something like `rtsp://192.168.1.20:8554/live`. From this folder, with the repository's venv active, put yours here:

```bash
PHONE="rtsp://192.168.1.20:8554/live"
```

With a password it is `rtsp://name:password@192.168.1.20:8554/live`. Run every command below in the same terminal, so it remembers `$PHONE`.

On WSL2 nothing extra is needed: the computer calls the phone, not the other way round.

## 2. Print

```bash
python scripts/calibrate.py sheets --out sheets.pdf
```

Print both pages **at 100 %** ("actual size", not "fit to page"), on ordinary matt paper. Measure the 100 mm bar on each page. If it isn't 100 mm, everything after this will be off, so print again.

- Page 1 is the calibration board. Tape it flat onto something stiff.
- Page 2 has the four corner markers. Cut along the grey lines.

## 3. Measure the lens (once per app and resolution)

```bash
python scripts/calibrate.py photos --device "$PHONE" --out photos
```

A window shows what the phone sees, and takes photos by itself. Hold the board in view, keep it still for a moment, then move or tilt it. Vary the distance, tilt it up to about 30°, and cover the edges and corners of the picture too. It stops after 20.

```bash
python scripts/calibrate.py camera --images photos --out camera.json
```

The reprojection error should be below 1 pixel, and is often below 0.5. If it is higher, empty the folder and take the photos again, holding the board stiller.

## 4. Set up the table

1. Tape the markers down as page 2 says: 664 mm apart across and 464 mm down, centre to centre, all the same way up. Both diagonals should be 810 mm.
2. Put the phone above the middle, so that all four markers are in the picture with some room around them. If they don't fit, raise it.
3. Lock focus, exposure and white balance now, with the table empty and the light as it will stay.

```bash
python scripts/calibrate.py check --device "$PHONE" --camera camera.json
```

It says `Ready.`, or what to fix.

## 5. Run

```bash
python scripts/live.py --device "$PHONE" --camera camera.json --no-improve
```

1. With the table **empty**, press **B**. That photo is what everything is compared with, so anything left on the table becomes invisible. If something is still there it asks; press **B** again only if the table really is clear.
2. Put a box down. Its cells turn hatched, and robots go round it.
3. Hold a hand over the table. Its cells turn amber, and robots near it hold.
4. Cover two corner markers. Every robot stops until you uncover them.

If the light changes, or you move the phone, clear the table and press **B** again.

**Teaching it.** If the map is wrong about a cell, middle-click that cell on the map. With a real camera there is no renderer that knows the truth, so your clicks are the best lessons it gets. After 60 useful cases it trains a new model in the background and tests it, on rendered scenes. It then asks: press **U** to try the new model on your table. For the first sessions, leave learning off with `--no-improve`, so you know what you are looking at. Open only one window at a time; a second one won't learn.

## 6. Record something

```bash
python scripts/record_session.py --device "$PHONE" --camera camera.json --seconds 60 --lighting "ceiling lamp, evening"
```

Start with the table empty for 5 seconds, then boxes, a hand, a box in the table's colour, and a lamp switched on. These recordings are what is missing most: they show whether the results from rendered frames hold for real ones. They go to `data/sessions/`, which git ignores, so nothing you film is published.

To see how late the phone's picture is, point it at this screen:

```bash
python scripts/measure_latency.py --device "$PHONE"
```

## When something is wrong

| It says, or does | Try |
|---|---|
| `no picture from …` | Open the same address in VLC on the computer. If that fails too, it is the app or the Wi-Fi: guest networks often keep devices apart. |
| `calibration is for 1280×720` | The app changed resolution. Set it back, or repeat step 3. |
| Corner markers not seen | Glare, a curled edge, or a marker partly out of the picture. |
| `the markers don't fit the table` | Two markers swapped or turned, or the distances are off. |
| Many blocked cells on an empty table | Press B again. If they come back, exposure or white balance isn't locked. |
| Robots react late | Choose MJPEG instead of RTSP, a lower quality, or sit closer to the router. |
