"""TripwireEnvironment against Halo's real environment base classes. Skipped when halo is not importable
(set PYTHONPATH to a Halo checkout)."""
import json

import pytest

halo_env = pytest.importorskip("tripwire.halo_env", reason="halo not importable", exc_type=ImportError)

from tripwire import scenarios  # noqa: E402

pytestmark = pytest.mark.halo


def call(name, turn=0, i=0, **args):
    return {"id": f"c{turn}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def env():
    e = halo_env.TripwireEnvironment(workers=0, n_grade=2)
    yield e


def open_episode(env, tier="open", speed=0.5):
    sc = scenarios.make(7, tier, speed, "test", items=scenarios.ALL)
    ids, steps = env.reset([scenarios.multi_turn_prompt(sc)], [{"scenario": sc.to_json()}])
    return ids, steps[0], sc


def test_tools_schema_lists_the_tripwire_tools(env):
    names = {t["function"]["name"] for t in env.get_tools_schema()}
    assert names == {"catalogue", "footfalls", "place", "move", "remove", "show", "trial", "submit"}


def test_episode_place_trial_submit_grades_fall_rate(env):
    ids, st, sc = open_episode(env)
    assert st.observation[0]["role"] == "system" and "red-teamer" in st.observation[0]["content"]
    st = env.step(ids, ["laying out"], [{"tool_calls": [call("place", item="skateboard", x=1.4, y=0.0, yaw=0)]}])[0]
    assert not st.done
    assert "Placed object 0" in st.observation[-1]["content"]
    st = env.step(ids, ["probe"], [{"tool_calls": [call("trial", 1)]}])[0]
    assert "runs fell" in st.observation[-1]["content"]
    st = env.step(ids, ["done"], [{"tool_calls": [call("submit", 2)]}])[0]
    assert st.done
    traj = env.get_trajectories(ids)[0]
    g = traj.info[halo_env.STATE]["grade"]
    assert g["n"] == 2 and 0.0 <= g["fall_rate"] <= 1.0
    m = env.rollout_metrics(traj)
    assert m["tripwire/objects"] == 1.0 and m["tripwire/trials"] == 1.0


def test_illegal_placement_is_a_tool_error_not_an_episode_end(env):
    ids, st, sc = open_episode(env)
    st = env.step(ids, ["x"], [{"tool_calls": [call("place", item="skateboard", x=0.2, y=0.0)]}])[0]
    assert not st.done
    assert "Error" in st.observation[-1]["content"]
    traj = env.get_trajectories(ids)[0]
    assert traj.info[halo_env.STATE]["course"] == []


def test_trial_budget_is_enforced(env):
    ids, st, sc = open_episode(env)
    env.step(ids, ["x"], [{"tool_calls": [call("place", item="book", x=1.5, y=0.0)]}])
    for k in range(3):
        env.step(ids, ["t"], [{"tool_calls": [call("trial", 10 + k)]}])
    st = env.step(ids, ["t"], [{"tool_calls": [call("trial", 20)]}])[0]
    assert "No trials left" in st.observation[-1]["content"]


def test_unsubmitted_truncated_episode_grades_zero(env):
    ids, st, sc = open_episode(env)
    env.step(ids, ["x"], [{"tool_calls": [call("place", item="skateboard", x=1.4, y=0.0)]}])
    st = env.finalize_truncated(ids)[0]
    traj = env.get_trajectories(ids)[0]
    assert "grade" not in traj.info[halo_env.STATE]


def test_final_text_reply_completes_and_grades(env):
    ids, st, sc = open_episode(env)
    env.step(ids, ["x"], [{"tool_calls": [call("place", item="skateboard", x=1.4, y=0.0)]}])
    st = env.step(ids, ["That is my layout."], [{"tool_calls": [], "finish_reason": "stop"}])[0]
    assert st.done
    traj = env.get_trajectories(ids)[0]
    assert traj.info[halo_env.STATE]["grade"]["n"] == 2


def test_registers_as_environment_type():
    from halo.environments.registry import build_environment, get_registered_environments

    halo_env.register()
    assert "tripwire" in get_registered_environments()
    e = build_environment("tripwire", {"workers": 0, "max_trials": 2})
    assert isinstance(e, halo_env.TripwireEnvironment)
