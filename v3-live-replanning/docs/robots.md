# Robots (M6)

The radio protocol, the robot's own safety rules and the controller, against simulated robots. [Back to the overview](../README.md).

Code: [robots/](../robots/). No robots have been bought yet. Everything around them is built, and only the hardware is made up: the simulated robots run at uneven speeds, slip a little, and are reached over a radio that delays, loses and repeats messages.

![Simulated robots seen by the rendered camera, with failures along the way](v3-robots.gif)

*Six simulated robots. A box lands on the table, the camera goes dark, the controller crashes and is replaced, and R5 can't be reached for a while. Left: the rendered camera. Right: what the engine plans on. Recorded with [scripts/robots_demo.py](../scripts/robots_demo.py).*

- **A move ends when the camera says so** ([robots/fleet.py](../robots/fleet.py)). The engine works as before, but a move is finished only when the robot reports it *and* its marker is seen in the new cell. Until then the robot keeps both cells, and nobody else enters them.
- **In the plan, or out of it.** The plan counts only on robots that answer and are where it has them. A robot that is silent for 1 s, gets nowhere for 5 s, sits 5 mm or more off its place, or finds something in its way for 1.5 s is taken out: the cells its body covers, or may still reach, are blocked, and the others drive around it. The controller steers it to the centre of a free cell, and it rejoins once the camera sees it there. Every robot starts this way, so a restarted controller needs no memory of where anyone was.
- **Robots hold,** mid-move if need be, while there is no fresh picture, while their marker can't be seen, or while something, or another robot, is seen in the cell they are heading for.
- **Everything stops,** until someone resets it, when a robot is seen 25 mm or more off its line, when a robot's own emergency button is pressed, or when a stop is ordered. Stops are numbered, and a reset clears only those that had been reported when it was pressed.
- **The robot's own rules** ([robots/firmware.py](../robots/firmware.py)) don't trust the controller. A robot stops when what the controller knows about it is more than 0.5 s old by the robot's own clock, so messages held up on the way don't keep it going. It moves at most one cell per command, keeps its own speed limit, and stays in an emergency stop until that very stop is reset.
- **Messages are signed** ([robots/protocol.py](../robots/protocol.py)) with HMAC-SHA256 and a key per session. Forged, changed, repeated or recorded messages are dropped, also while a robot is connecting.
- **Tests** ([tests/test_robots.py](../tests/test_robots.py)): 12 random layouts with 4 to 8 robots at 20 % message loss all arrive without touching. Things are broken on purpose, one at a time and in random combinations of up to 8: a controller crash with a real restart, lost links, a dark camera, hidden markers, jammed or misplaced robots, buttons, boxes, an eavesdropper replaying everything ever sent. No two robots touch, and once the fault is over everyone arrives. One test runs the whole chain on rendered frames with the learned model. The tests notice 20 of 21 deliberate breakages of these rules; the other is a tolerance that a stricter rule covers.
- **Limit:** robots of 40 mm in cells of 50 mm have 10 mm between them. A robot that suddenly drives sideways at full speed touches its neighbour before any camera can react. Real robots need more room, or bumpers.

`python scripts/robots_demo.py` runs six robots through a series of these failures (`--video out.mp4` films it).

*Found while building this,* by the tests above: a recorded greeting could end a robot's session; two connection bugs that only a lossy radio shows; and robots were boxed in by their own shadows, because the estimate of where the light is was up to 27 mm off. It now fits the whole shadow shape and was within 5 mm in five different lights.

*Found by an independent review afterwards,* and fixed, each with a test: two robots could touch without an alarm when one was parked off-centre; a reset could clear an emergency button pressed later; one silent robot could freeze the whole fleet, and nobody drove around it; robots stayed stuck after an impossible situation had passed; a robot under a hand drove off if the camera was slower than the engine; and delayed messages kept a robot driving. The fix was one design change rather than twelve patches: the in-or-out rule above.
