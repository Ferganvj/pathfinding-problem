# Independent review of PLAN.md (2026-12-19)

Written by a separate research agent that read the plan, the v2 planner and primary sources. Spot-checked in the main session:
- The A* time-budget gap: confirmed in code (`a_star_low_level` takes no deadline; `solve_cbs` checks time only after a node expansion, `cbs.py:189`).
- The benchmark: re-run for 8 robots, it reproduced within noise (median 16 / 38 / 176 ms at 10 / 20 / 30 % obstacles; 29, 26, 18 of 30 solved within 1 s).
- Prioritized-planning incompleteness (Ma et al., AAAI 2019): confirmed.
- LaCAM completeness (Okumura, AAAI 2023): confirmed.
- The `pypibt` repository: exists. Check its licence before copying any code; `py-lacam` wasn't independently confirmed.
Items marked UNVERIFIED below were not read in full by the agent.

## Verdict

The architecture is right: a headless engine, the MapSource seam, a stitched-trajectory safety test, replanning from the cell each robot is moving into, and order-keeping execution in M6. The weak point is the planning and execution core: the fallback isn't guaranteed, repeated replanning can deadlock or livelock, the background thread has unhandled hazards, and real-robot execution is left too late (M6 instead of M2). The fixes are well known and cheap enough for one developer.

## Gaps, ranked

| # | Severity | Gap | Fix |
|---|---|---|---|
| G1 | Critical | Prioritized planning is provably incomplete, so it fails on exactly the hard cases where CBS times out. Repeated windowed or real-time replanning can deadlock or livelock. | Fallback chain: CBS (budget) → PIBT/LaCAM (fast; LaCAM is complete) → all robots HOLD. Keep the old plan when it is still valid; only switch to a new one if the gain clears a threshold. |
| G2 | High | M2–M3 assume lockstep timing. Real robots run early or late, and "following" moves become unsafe. | Run plans through an Action Dependency Graph (ADG) executor from M2 onward. Simulate random speed factors and stalls. |
| G3 | High | Background thread: the GIL makes pygame stutter, a running thread can't be cancelled, plans arrive stale, noisy frames trigger replanning every frame. | Planner in a separate `multiprocessing.Process`. Give it versioned immutable snapshots and re-check results on arrival. Keep one job in flight, merge triggers, debounce. Tests use a synchronous planner and a simulated clock. |
| G4 | High | "Median under 100 ms" hides a heavy tail, and the budget isn't enforced inside A*. The planned speed-ups are only constant-factor. Node cost and A* cost don't match when congestion is on. | Report the share solved within budget plus p95/p99. Pass a deadline into A*. Use a true-distance heuristic (BFS from each goal), conflict-avoidance tie-breaking, ICBS cardinal conflicts, target reasoning, and optionally EECBS. Keep congestion out of the core. |
| G5 | High | "Others replan without it" leaves a stuck robot as a hidden obstacle, which can cascade. | Keep the stuck robot in the problem, with a temporary goal (its current cell, or the nearest reachable cell). |
| G6 | High (M5) | MOG2 background subtraction absorbs boxes that stay still. Robots show up as obstacles. Lens distortion and marker height (parallax, about half a cell) skew positions. Hands and occlusions aren't handled. | A fixed reference background or HSV colour segmentation. Mask out robot footprints. Calibrate the camera, and use a separate homography (or solvePnP) for marker height. Per-cell filtering with asymmetric hysteresis, an "unknown" state, obstacle inflation. MapSource returns full snapshots with a health flag. |
| G7 | Med-High | No fail-safe behaviour for stale perception, a failed planner, or a hand next to a robot. | A per-move safety check (shield) in the executor. Watchdogs that HOLD when frames or plans are stale. Heartbeat stop in robot firmware; e-stop in M6. |
| G8 | Medium | The stitched collision check alone isn't enough. | An independent validator: no teleports, legal moves only, never on a blocked cell, no following conflicts under delays, bounded-time liveness. Hypothesis stateful tests. MovingAI benchmark maps. |
| G9 | Med-Low (later High) | Security. | Never unpickle network data. Limit image sizes (Pillow decompression-bomb guard). For robot links: localhost/LAN only, authentication/TLS, schema and range checks, sequence numbers. |
| G10 | Low | Scope. | A tabletop is only about 10×7 to 12×8 cells. Cell size ≈ robot diameter plus a margin. Aim for 4–8 physical robots. |

## Milestone changes

- **M1:**
  - deadline-aware A*
  - true-distance heuristic
  - conflict-avoidance tie-breaking
  - cardinal conflicts and target reasoning
  - no congestion in the core
  - benchmark on our maps plus 3–4 MovingAI maps

  Done when the success rate within 100 ms and p95 are reported, and are no worse than v2's baseline.
- **M2:**
  - fallback chain CBS → PIBT/LaCAM → HOLD
  - ADG executor with simulated delays
  - versioned snapshots
  - temporary goals for stuck robots
  - per-move shield
  - Hypothesis stateful tests

  Done when 1,000+ random edit and delay sequences run collision-free, every robot that can reach its goal does so within a time bound, and a zero CBS budget still completes through the fallback.
- **M3:** planner in its own process, and the UI shows the planner used and the plan version. Done when the frame rate stays stable with the planner at full CPU.
- **M4 (replaced):** recorded-video replay plus a calibration tool: camera calibration, homography, reference background, per-cell filtering, the unknown state. Perception gets regression tests without hardware. Image-file maps become a small extra.
- **M5:** done when a box placed or removed triggers a reroute within a measured latency, a hand over the table drives the affected cells to unknown/HOLD, and occluding a corner marker causes a safe stop.
- **M6:** reuse the M2 ADG executor unchanged. Add heartbeat watchdogs, an e-stop, and parallax-corrected robot localisation.

## Key references
- Ma, Harabor, Stuckey, Li, Koenig. *Searching with Consistent Prioritization for MAPF.* AAAI 2019. https://arxiv.org/abs/1812.06356 (PP incompleteness; checked)
- Okumura. *LaCAM: Search-Based Algorithm for Quick MAPF.* AAAI 2023. https://arxiv.org/abs/2211.13432 (complete; checked)
- Okumura et al. *Priority Inheritance with Backtracking for Iterative MAPF* (PIBT). AIJ 2022. https://arxiv.org/abs/1901.11282 ; Python: https://github.com/Kei18/pypibt
- Liang et al. *Real-Time LaCAM for Real-Time MAPF.* SoCS 2025. https://arxiv.org/abs/2504.06091
- Li et al. *Lifelong MAPF in Large-Scale Warehouses* (RHCR). AAAI 2021. https://arxiv.org/abs/2005.07371
- Veerapaneni et al. *Windowed MAPF with Completeness Guarantees.* AAAI 2025. https://arxiv.org/abs/2410.01798
- Li, Ruml, Koenig. *EECBS.* AAAI 2021. https://arxiv.org/abs/2010.01367
- Hönig et al. *Persistent and Robust Execution of MAPF Schedules in Warehouses* (ADG). RA-L 2019 (UNVERIFIED)
- Hönig et al. *MAPF with Kinematic Constraints* (MAPF-POST). ICAPS 2016 (UNVERIFIED)
- Okumura et al. *Offline Time-Independent Multi-Agent Path Planning.* IJCAI 2022. https://arxiv.org/abs/2105.07132
- Stern et al. *MAPF: Definitions, Variants, and Benchmarks.* SoCS 2019. https://arxiv.org/abs/1906.08291 ; https://movingai.com/benchmarks/mapf.html
- Jiang et al. *Scaling Lifelong MAPF to More Realistic Settings* (League of Robot Runners). 2024. https://arxiv.org/abs/2404.16162
- OpenCV ArUco, calibration and MOG2 documentation; Python `concurrent.futures`, `pickle` and free-threading docs; Hypothesis stateful testing docs. Links are in the agent's full report.

---

# Second review (2026-12-19, after the plan revision)

A fresh agent reviewed the revised plan. Checked in the main session:
- The GPU is an RTX 3050 Ti Laptop with 4 GB of VRAM; WSL sees 7.8 GB of RAM (`nvidia-smi`, `free`).
- This WSL kernel (6.6.87.2) includes `uvcvideo`, so webcams work once forwarded with usbipd, with no custom kernel.
- The rotation-cycle problem: the 2019 paper itself wasn't re-read, but the logic holds. In a rotation every robot enters a cell that another robot is leaving at the same moment, so in the ADG each robot's move waits on the next, and the dependencies form a cycle.
- Not done: the agent's cycle-frequency experiment. It imports downloaded third-party code (`pylacam`) together with the repo code, auto mode blocked it, and it wasn't run.

## Verdict
The first review is mostly folded in and the overall shape is right. The remaining gaps are in how the parts connect: plans with rotations give a cyclic ADG, which deadlocks the executor; the replanning hand-off isn't defined; liveness under a time budget isn't argued; and several sections contradict each other. M7/M8 point the right way but are under-specified, and the 4 GB GPU limits model choice.

## New gaps, ranked
| # | Severity | Gap | Fix |
|---|---|---|---|
| 1 | Critical | CBS, PIBT and LaCAM all allow rotations, which make the ADG cyclic, so the executor deadlocks (Hönig et al. 2019). | Make "ADG is acyclic" part of plan validity. Add Hönig's rotation constraint to CBS; reject or repair rotation cycles in PIBT/LaCAM; add a Hypothesis property that every executed plan has an acyclic ADG. Keep following moves allowed, since the ADG orders them safely. |
| 2 | High | Replanning hand-off undefined; "finish current move" contradicts "commit 1–2 actions". | Use Hönig et al.'s commit cut (Alg. 2): the committed horizon is sized from p95 planning time and closed under ADG predecessors, and the new plan starts from the post-cut states. Drop any result that doesn't start at the cut. |
| 3 | High | No liveness under time limits: restarting a killed planner throws away progress, and robots could hold forever. | Let LaCAM keep its search across ticks (the Real-Time LaCAM approach, SoCS 2025). State the property: after the last map change, if solvable, every robot arrives within T steps. Test exactly that. |
| 4 | High | Standalone PIBT isn't a safe one-shot fallback, and LaCAM already runs PIBT inside. | Chain: CBS (deadline) → persistent LaCAM with PIBT generator → HOLD. Use the `pibt` branch of `Kei18/pylacam` (MIT), not its random-action main branch. |
| 5 | High | Each robot being able to reach its goal doesn't mean all robots can do so together; a temporary goal can block another robot's route. | Choose temporary goals by rule: nearest free cell, not another robot's goal, not in a corridor. Robots without goals can be pushed aside. Show robots that can't jointly reach their goals. Enforce distinct goals. |
| 6 | Medium | "Valid plan" and HOLD undefined. | Valid plan: starts at the cut; remaining cells free in the current map version; no vertex or swap conflicts; acyclic ADG; current goals. Per-robot HOLD by default; global HOLD only for global faults; "no new plan yet" keeps valid plans running; define physical hold (stop at the next cell boundary). |
| 7 | Medium | Process details. | Set the start method explicitly (Python 3.14 defaults to forkserver on Linux). Keep a persistent worker with cooperative deadlines, kill at about 2× budget, and use `time.monotonic()` for timers. |
| 8 | Medium | No end-to-end latency budget. | Set a sense-to-act target; inflate obstacles by latency × speed; count the hysteresis delay. |
| 9 | Medium | Testing gaps. | Synchronous planner with a simulated clock; fault injection (a colliding planner must be caught); record and replay with seeds; latency tracking in CI; small perception clips via Git LFS or checksummed downloads. |
| 10 | Medium (later High) | Security items dropped. | Never unpickle network data; Pillow size guard; HMAC + sequence numbers + nonce on robot links; firmware speed cap and heartbeat; `torch.load(weights_only=True)` or safetensors; pinned weight hashes and a dependency lockfile; unbind usbipd when idle; keep raw video private. |
| 11 | Low-Med | Scope and ordering. | Split M2 into M2a (sync engine, validator, tests) and M2b (ADG, commit cut, process, delays). Build a minimal viewer early. Log data from M4. Do a first ML step (free space + anomaly, with marker-topped dummy blocks) before buying robots. Add dense 12×8 tabletop instances to the benchmark. |

## ML (M7/M8)
- **Framing:** predict floor vs not-floor; robots come from markers; obstacle = not-floor minus robots. "Unknown" comes from uncertainty, not a trained class. Start with a per-cell classifier on the rectified image.
- **Models for 4 GB of VRAM:** torchvision LRASPP-MobileNetV3 (3.2 M params) or DeepLabV3-MobileNetV3; a frozen DINOv2 backbone with a small head for low data; mixed precision. Avoid AGPL-licensed Ultralytics unless that licence is acceptable.
- **Environment model:** anomaly detection trained on empty-table images only (PatchCore, via anomalib, Apache-2.0). This gives "something new is here" with no labels.
- **Weak labels:** ignore a band around mask edges; find label errors with cleanlab; never feed model predictions back as labels without human review (confirmation bias). SAM 2 inside CVAT or Label Studio helps with labelling.
- **Test set:** human-labelled and independent of the classical pipeline. Split by session or lighting, not by frame. Named slices (shadows, glare, hands, floor-coloured objects). The primary metric is the missed-obstacle rate, with bootstrap CIs; keep a sealed set that is rarely used.
- **Uncertainty:** temperature scaling, a small ensemble, and a conformal threshold for "unknown". Watch for drift, since conformal guarantees assume no distribution shift.
- **Fusion rule (write it down):** OR-fusion by default. Let ML clear classical false positives only under strict conditions. A model saying "robot" with no marker present never becomes free space.
- **M8:** retrain on the full cumulative dataset; gate on no per-slice regression (paired test); shadow mode, then deploy, with rollback; random-sample logging; drift monitors; a manifest per model.

## Platform corrections
- WSLg also works on Windows 10 build 19044+, not only Windows 11.
- Current WSL kernels include `uvcvideo`; measure USB/IP frame rate.
- WSL limits: pinned memory is restricted, and RAM defaults to 50% of the host (raise it in `.wslconfig` for training).
- Robots on the LAN can't reach WSL2 under default NAT: use mirrored networking plus a firewall rule, or run on native Linux.
- Also set `SDL_AUDIODRIVER=dummy` in tests; SDL3 renames the video variable but keeps the old one.
- CI installs CPU-only torch; ML dependencies are an optional extra; keep the repo on the Linux filesystem.

## Corrections to the first review
- `py-lacam` exists (now `Kei18/pylacam`, MIT). Use its `pibt` branch.
- "LaCAM is complete" doesn't mean it finishes within 100 ms; only HOLD is guaranteed in time.
- A fixed reference background fails differently (lighting drift shows up as obstacles), so the plan needs a rule for refreshing it.
- Parallax depends on the rig: offset ≈ marker height × distance off-axis ÷ camera height. Compute it for the real setup.

## Key new references
- Hönig, Kiesel, Tinka, Durham, Ayanian. *Persistent and Robust Execution of MAPF Schedules in Warehouses.* RA-L 2019. https://act.usc.edu/publications/Hoenig_RAL2019.pdf
- Liang et al. *Real-Time LaCAM.* SoCS 2025. https://arxiv.org/abs/2504.06091
- Röger, Helmert. *Non-Optimal MAPF Is Solved (Since 1984).* SoCS 2012.
- Roth et al. *PatchCore.* CVPR 2022. https://arxiv.org/abs/2106.08265
- Arazo et al. *Pseudo-Labeling and Confirmation Bias.* 2019. https://arxiv.org/abs/1908.02983
- Northcutt et al. *Confident Learning.* JAIR 2021. https://arxiv.org/abs/1911.00068
- Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017. https://arxiv.org/abs/1706.04599
- Angelopoulos et al. *Conformal Risk Control.* https://arxiv.org/abs/2208.02814
- Ravi et al. *SAM 2.* 2024. https://arxiv.org/abs/2408.00714
- Oquab et al. *DINOv2.* 2023. https://arxiv.org/abs/2304.07193
- Sculley et al. *Hidden Technical Debt in ML Systems.* NeurIPS 2015.
- NVIDIA CUDA on WSL guide; Microsoft WSL docs (USB, GUI apps, networking, config); Python multiprocessing docs.
