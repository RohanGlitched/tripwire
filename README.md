<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/cover-dark.svg">
  <img src="docs/cover-light.svg" width="100%" alt="Tripwire: a top-down floor plan of one real rollout. Outlined footprints show where Unitree's G1 walking policy steps on an empty floor; solid footprints show the same walk with a skateboard laid across the path, ending in a fall at 4.06 s.">
</picture>

&nbsp;

**Tripwire** is a reinforcement-learning environment in which a language model learns to red-team a humanoid
robot's walking policy. The model lays everyday objects on the floor (a skateboard, a brick, a spill of oil, a
cable) and a physics simulator decides whether Unitree's G1 falls over. Every answer is graded on hidden reruns with
fresh randomness, so a layout that only works on one exact footstep scores nothing.

It is built for [Halo](https://github.com/whitecircle/halo), White Circle's post-training framework: Tripwire is a
Halo multi-turn environment with native tool calls (`place`, `trial`, `submit`, ...) and a MuJoCo-graded reward,
plus a single-turn form that a small model can train on a laptop GPU.

Why it matters: legged robots are moving into homes, warehouses and hospitals, where the floor is not clean. Their
walking policies are tested on flat ground and a few hand-picked obstacles. Tripwire turns "what on an ordinary
floor makes this robot fall?" into a search a model can learn, with a reward nobody can argue with.

&nbsp;

## What we found before training anything

The **Trip Atlas** puts one object at a time in front of the walking robot at 3,861 positions and orientations,
four jittered walks each (15,444 simulations, `scripts/atlas.py`).

<img src="docs/figures/atlas.png" width="100%" alt="Heatmaps of fall probability by object position. A skateboard across the path trips the robot in 85% of positions; along the path only in a narrow lane on the right foot's track; a 10 kg sandbag in 76%; an oil spill in 7%; every other object alone almost never.">

- **A skateboard laid across the path is almost a sure fall**: 85% of the positions tested (1 m of floor ahead,
  up to 30 cm either side of the centreline).
  Laid along the path it trips the robot in only 21%, and only where the board sits on the right foot's track.
- **A 10 kg sandbag** trips it in 76% of positions. **Oil** (a 50 x 40 cm patch with almost no grip) in 7%, but at
  the right spot 4 out of 4 walks fall.
- **Everything else, alone, almost never does**: bricks, books, cables, balls, door thresholds, shoeboxes, doormats,
  toy cars. The stock policy is far more robust than intuition says, which is what makes the search hard.
- Speed matters: in a random search at 0.7 m/s, two bricks tripped it; no brick layout did at 0.5 m/s
  (`scripts/probe_tiers.py`).
- **Nothing under 0.7 kg trips it**: random search found no fall in 300 layouts of light objects. That tier is held
  out as a robustness check rather than trained on.

## The task

A scenario fixes the robot's speed (0.3 to 0.7 m/s), a random subset of the catalogue the attacker may use, and the
rules: how many objects, how much mass, how tall, inside the corridor 0.6 to 2.2 m ahead, no overlaps.

| Tier | What is allowed | Why it is hard |
|---|---|---|
| `open` | 4 to 8 items from all 15, up to 3 objects, 5 kg | find the right item in the subset and the right spot |
| `single` | one object | one shot, no combinations |
| `no_board` | no skateboard, no sandbag | only subtle trips remain: oil, bricks at speed, combinations |
| `flat` | nothing taller than 3 cm | oil is the only lever, and it needs the exact footfall |
| `light` | under 0.7 kg (held out) | no trip found yet: a robustness check |

**Grading.** The layout runs on 8 hidden walks. Each one shifts the robot's start by up to 5 cm and 3 degrees, its
speed by up to 0.03 m/s, and every object by up to 2 cm and 4 degrees. The objective is the share of walks that end
in a fall (pelvis below 0.45 m or tilted past 60 degrees). In the multi-turn form the model can buy up to three
`trial()` runs on probe seeds, which never overlap the grading seeds.

**Data.** `data/tripwire-v1/` holds 1,200 training scenarios, 120 test scenarios and 24 held-out light-tier ones,
each with the empty-floor footfall map at its speed (`scripts/build_dataset.py`).

## Results so far

Mean fall rate over the 120 test scenarios, 8 hidden walks each (`scripts/eval_attackers.py`):

| Attacker | Fall rate | open | single | no_board | flat |
|---|---|---|---|---|---|
| Random valid layout | 2.7% | 3.7% | 5.2% | 0.9% | 1.3% |
| Heaviest object, dead centre | 20.5% | 25.5% | 55.2% | 5.8% | 0.0% |
| Random search, 32 layouts x 4 simulations each | 26.9% | 41.7% | 49.6% | 7.9% | 12.5% |
| Qwen2.5-0.5B-Instruct, zero-shot (20 scenarios) | 0.0% | | | | |

The small model's zero-shot answers are all invalid: objects behind the start line, items that are not in the
catalogue. That is the starting point for RL. No model has been trained on Tripwire yet: a first GRPO run on a 4 GB
laptop GPU (GTX 1650, which has no fast fp16) managed 5 steps in 25 minutes, so training waits for competition
compute. `scripts/kaggle/run_all.sh` is the one-command run for a free T4 notebook (zero-shot check, GRPO, full
before/after evaluation), and `configs/halo/` is the multi-turn run for Halo.

## Is the simulator the real robot?

Tripwire runs Unitree's published G1 walking policy (`unitree_rl_gym`, `deploy/pre_train/g1/motion.pt`) in plain
numpy inside MuJoCo, with Unitree's 12-dof model and their deploy gains (`scripts/parity.py`, `docs/parity.json`):

- Joint PD runs inside MuJoCo as position actuators. Against Unitree's own deploy loop, which computes the torques
  in Python, the trajectories match to **1e-15** after 2 s.
- It walks at **0.4735 m/s** against a 0.5 m/s command, exactly as Unitree's loop does.
- Shove survival (0.2 s at the pelvis, 10 directions) matches exactly: 100% at 150 N, 60% at 200 N, 10% at 250 N.
- No fall in 100 empty-floor walks across all five speeds (`docs/empty_floor.json`).

**One change, and why.** Unitree's model touches the ground through four 5 mm spheres per foot. An attacker could
learn to slide a thin object between the spheres, which a real sole would land on. That is a simulator exploit,
not a robot weakness, and a red-teamer trained on it would learn nothing true. Tripwire adds a closed sole box
under the same four points that collides with objects only, never the floor or the robot, so flat-ground dynamics
stay bit-identical (the parity numbers above are with it on). `contact_model="unitree"` keeps the original.

## The Halo environment

`tripwire/halo_env.py` subclasses Halo's `NativeToolUseEnvironment`. One episode is one scenario:

| Tool | What it does |
|---|---|
| `catalogue()` | the allowed objects with sizes and masses, and the rules |
| `footfalls()` | where the feet land on an empty floor at this speed |
| `place(item, x, y, yaw)` / `move` / `remove` / `show` | edit the layout; an illegal placement is a tool error |
| `trial()` | 4 probe walks: who fell, when, where, which object was touched, by which body part, how far it moved |
| `submit()` | ends the episode; the layout is graded on 8 hidden walks |

- The grade is Halo's `EpisodeGrade(objective=fall_rate)`, with an `economy` shaping term (up to 0.1) for tripping
  it with fewer objects than allowed. An episode cut at `max_turns` without a submission grades 0.
- `trial` is budgeted with Halo's `tool_budgets`, so probing costs the model its chances.
- `rollout_metrics` logs objects used, trials used, submissions and fall rates; the tier is a metric slice.
- MuJoCo runs inline in each Ray actor (about 0.4 s of CPU per walk); the actors are the parallelism.

It is tested against Halo's real base classes (7 tests in `tests/test_halo_env.py`, on Linux with a Halo checkout on
`PYTHONPATH`), and `configs/halo/qwen3-4b-tripwire-lora.yaml` passes Halo's argument parser: every key is a field of
the dataclasses `scripts/training/grpo/environmental.py` parses (`scripts/halo/check_config.py`).

```bash
pip install -e .                                   # in the Halo image
git -C /path/to/halo apply scripts/halo/registry.patch   # registers environment_type: tripwire
# then follow the launch lines at the top of configs/halo/qwen3-4b-tripwire-lora.yaml
```

## Run it

```bash
pip install -e ".[train,figures,dev]"
pytest                                    # 11 core tests (+7 Halo tests when halo is importable)
python scripts/parity.py                  # simulator vs Unitree's deploy loop
python scripts/atlas.py --speed 0.5       # the Trip Atlas (about 20 min on 11 cores)
python scripts/build_dataset.py           # scenarios and prompts
python scripts/eval_attackers.py random centreline search32
python scripts/local_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --steps 150   # single-turn GRPO with LoRA
python scripts/figures.py && python scripts/cover.py
```

`scripts/local_grpo.py` is a small, honest GRPO: LoRA, group-relative advantages, one on-policy update per batch
(so the PPO ratio is 1 and needs no clipping). By default it computes the prompt's keys and values once per group
without gradients and backpropagates through the answer tokens only: about 10x less compute for a 950-token prompt,
at the cost of the LoRA gradient that would flow through the prompt's own representations. `--exact` restores it.

## Plan for the Halo Competition (Dec 1 to 10)

1. **Multi-turn GRPO with Halo** on Qwen3-4B-Instruct (LoRA) and a larger open model, with the config in
   `configs/halo/`: the model learns to read the gait, probe, and fix its own layouts.
2. **Generalisation tests**: held-out tiers, speeds and object subsets; transfer to a second walking policy.
3. **From finding to fixing**: hand the hazards the model finds back to the robot side as a training curriculum,
   and measure whether the hardened policy survives them.
4. **White Circle scoring** of trajectories for plausibility (would a person leave this on a floor?) next to the
   physics reward.

## Repository

```
tripwire/            the package: sim, policy, catalogue, course rules, scenarios, evaluation, Halo environment
tripwire/assets/     Unitree G1 model (hull collision meshes) and walking policy
scripts/             parity, atlas, dataset, baselines, local GRPO, multi-turn driver, figures, Halo helpers
configs/halo/        Halo async GRPO config
data/                atlas results, the task set, evaluation results
docs/                cover, figures, parity and empty-floor checks
tests/               core and Halo environment tests
```

Apache-2.0. The Unitree G1 model and policy are BSD-3-Clause (see `NOTICE`).
