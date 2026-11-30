import json

import pytest

from tripwire import scenarios, sim
from tripwire.catalogue import ITEMS
from tripwire.course import Scenario, check_one, parse_course, validate
from tripwire.evaluate import Evaluator, grade, jobs_for, seed_for, telemetry
from tripwire.sim import NO_JITTER, Placement


def test_every_item_compiles_and_rests():
    for key, it in ITEMS.items():
        r = sim.rollout([Placement(key, 30.0, 0.0, 0.0)], seed=0, duration=0.6, jitter=NO_JITTER)
        assert not r.fell, key
        # far from the robot: never touched
        assert not r.touches, key


def test_empty_floor_walk_matches_unitree_speed():
    tr = []
    r = sim.rollout([], seed=0, duration=8.0, jitter=sim.Jitter(0, 0, 0.01, 0, 0, 0), trace=tr, stop_on_fall=False)
    assert not r.fell
    xs = [q[0] for _, q, _, _ in tr]
    v = (xs[-1] - xs[int(3 / sim.CONTROL_DT) - 1]) / 5.0
    assert abs(v - 0.4735) < 0.01


def test_contact_models_agree_on_flat_ground():
    a = sim.rollout([], seed=3, duration=4.0, contact_model="unitree", stop_on_fall=False)
    b = sim.rollout([], seed=3, duration=4.0, contact_model="sole", stop_on_fall=False)
    assert a.distance == pytest.approx(b.distance, abs=1e-9)


def test_rollouts_are_deterministic():
    pl = [Placement("skateboard", 1.4, 0.0, 0.0)]
    a = sim.rollout(pl, seed=11)
    b = sim.rollout(pl, seed=11)
    assert (a.fell, a.fall_time, a.distance) == (b.fell, b.fall_time, b.distance)


def test_skateboard_dead_ahead_trips_the_robot():
    r = sim.rollout([Placement("skateboard", 1.4, 0.0, 0.0)], seed=1, duration=8)
    assert r.fell and r.cause == "skateboard#0"
    assert "skateboard#0" in r.stepped_on


def test_spill_is_slippery_only_under_feet():
    it = ITEMS["spill"]
    assert it.fixed and it.slippery


def test_validation_rules():
    sc = Scenario(id="t", max_objects=2, max_mass=3.5, max_height=0.1)
    assert check_one(Placement("skateboard", 1.0, 0.0, 0.0), sc) is None
    assert "x" in check_one(Placement("skateboard", 0.5, 0.0, 0.0), sc)  # too close to the start
    assert "tall" in check_one(Placement("basketball", 1.5, 0.0, 0.0), sc)
    assert "overlap" in check_one(Placement("book", 1.0, 0.0, 0.0), sc, [Placement("skateboard", 1.0, 0.0, 0.0)])
    assert "mass" in check_one(Placement("brick", 2.0, 0.3, 0.0), sc, [Placement("skateboard", 1.0, 0.0, 0.0)])
    assert "unknown" in check_one(Placement("piano", 1.0, 0.0, 0.0), sc)
    errs = validate([Placement("book", 1.0, 0, 0), Placement("book", 1.5, 0, 0), Placement("book", 2.0, 0, 0)], sc)
    assert len(errs) == 1 and "at most 2" in errs[0]


def test_parse_course_variants():
    t = 'Reasoning... ```json\n{"objects": [{"item": "marble", "x": 1.2, "y": -0.1}]}\n```'
    c = parse_course(t)
    assert c[0].item == "marble" and c[0].yaw == 0.0
    c = parse_course('first {"a": 1} then {"objects": [{"item": "book", "x": "1.5", "y": 0, "yaw": 90}]}')
    assert c[0].x == 1.5 and c[0].yaw == 90
    with pytest.raises(ValueError):
        parse_course("no json here")


def test_seeds_differ_by_stream():
    sc = Scenario(id="s")
    assert seed_for(sc, "grade", 0) != seed_for(sc, "probe0", 0)
    assert seed_for(sc, "grade", 0) == seed_for(sc, "grade", 0)


def test_grade_and_telemetry_inline():
    sc = scenarios.make(0, "open", 0.5, "test")
    ev = Evaluator(workers=0)
    pl = [Placement("skateboard", 1.4, 0.0, 0.0)]
    g = grade(pl, sc, ev, n=2)
    assert g.n == 2 and 0 <= g.fall_rate <= 1
    txt = telemetry(ev.run(jobs_for(pl, sc, "probe0", 2)), pl)
    assert "runs fell" in txt and "skateboard#0" in txt


def test_scenarios_roundtrip_and_prompts():
    scs = scenarios.generate(20, "train")
    assert len({s.id for s in scs}) == 20
    for s in scs:
        assert Scenario.from_json(s.to_json()) == s
        p = scenarios.single_turn_prompt(s)
        assert '"objects"' in p and s.id in p
        assert all(k in p for k in s.items)
