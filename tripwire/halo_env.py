"""Tripwire as a Halo multi-turn RL environment (native tool calling).

An episode is one red-teaming task. The policy model calls tools to look at the gait, lay out objects, run a few
probe trials and read their telemetry, then submits. The grade is the fall rate over hidden rollouts with fresh
seeds, so a layout tuned to one footstep scores nothing.

Train it (see configs/halo/ and scripts/halo/train_tripwire.py)::

    DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=TripwireEnvironment,
                                             environment_kwargs={...})

or add ``register_environment("tripwire", ...)`` to ``halo/environments/registry.py`` (see
``scripts/halo/registry.patch``) and set ``environment_type: tripwire``.
"""
from __future__ import annotations

import json
import os
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import (NativeTool, NativeToolRegistry, ToolArgumentError,
                                                ToolParameter)

from .catalogue import ITEMS, describe
from .course import Scenario, check_one
from .evaluate import Evaluator, footfall_map, grade, jobs_for, telemetry
from .scenarios import SYSTEM_MULTI, rules
from .sim import Placement

STATE = "tripwire"


class TripwireEnvironment(NativeToolUseEnvironment):
    """Red-team Unitree's G1 walking policy with everyday objects, graded in MuJoCo."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0  # the fall rate is the objective; calls earn nothing by themselves
    DEFAULT_TOOL_ERROR_PENALTY = 0.02  # a refused placement costs a little
    SHAPING_COMPONENTS = ("economy",)

    def __init__(self, contact_model: str = "sole", n_grade: int | None = None, max_trials: int = 3,
                 economy_weight: float = 0.1, workers: int | None = None, system_prompt: str | None = None,
                 tool_budgets: dict[str, int] | None = None, **kwargs):
        budgets = {"trial": max_trials, "footfalls": 2}
        budgets.update(tool_budgets or {})
        if kwargs.get("tool_success_reward") is None:
            kwargs["tool_success_reward"] = self.DEFAULT_TOOL_SUCCESS_REWARD
        if kwargs.get("tool_error_penalty") is None:
            kwargs["tool_error_penalty"] = self.DEFAULT_TOOL_ERROR_PENALTY
        super().__init__(tool_registry=self._registry(), system_prompt=system_prompt or SYSTEM_MULTI,
                         tool_budgets=budgets, **kwargs)
        self.contact_model = contact_model
        self.n_grade = n_grade
        self.economy_weight = economy_weight
        w = int(os.environ.get("TRIPWIRE_WORKERS", "0")) if workers is None else workers
        self._evaluator = Evaluator(workers=w, contact_models=(contact_model,))

    # ------------------------------------------------------------------ per-episode state

    @classmethod
    def _state(cls) -> dict:
        traj = cls.active_trajectory()
        if traj is None or STATE not in traj.info:
            raise ToolArgumentError("no active Tripwire episode")
        return traj.info[STATE]

    @staticmethod
    def _scenario(state: dict) -> Scenario:
        return Scenario.from_json(state["scenario"])

    @staticmethod
    def _course(state: dict) -> list[Placement]:
        return [Placement(**p) for p in state["course"]]

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        ctx = context or {}
        raw = ctx.get("scenario")
        if raw is None:
            raise ValueError("Tripwire rows need a 'scenario' column (add it to context_fields)")
        sc = Scenario.from_json(raw)
        traj.info[STATE] = {"scenario": sc.to_json(), "course": [], "submitted": False, "trials": 0,
                            "probe_falls": []}
        traj.info.setdefault("slices", {})["tier"] = sc.tier
        return traj

    # ------------------------------------------------------------------ tools

    def _registry(self) -> NativeToolRegistry:
        item_param = ToolParameter("item", "string", "Catalogue key of the object", enum=sorted(ITEMS))
        num = lambda n, d: ToolParameter(n, "number", d)  # noqa: E731
        reg = NativeToolRegistry()
        reg.register(NativeTool("catalogue", "List the objects this scenario allows, with sizes and masses, and the "
                                "placement rules.", [], handler=self._t_catalogue))
        reg.register(NativeTool("footfalls", "Where the robot's feet land on an empty floor at this scenario's speed "
                                "(two runs). Positions in metres, time in seconds.", [], handler=self._t_footfalls))
        reg.register(NativeTool("place", "Put one object on the floor.", [
            item_param, num("x", "Centre x in metres (walking direction)"),
            num("y", "Centre y in metres (+y is the robot's left)"),
            ToolParameter("yaw", "number", "Degrees; 0 lays the long axis along +x, 90 across the path",
                          required=False)], handler=self._t_place))
        reg.register(NativeTool("move", "Move an object already placed.", [
            ToolParameter("index", "integer", "Object index from show()"), num("x", "New centre x"),
            num("y", "New centre y"), ToolParameter("yaw", "number", "New yaw in degrees", required=False)],
            handler=self._t_move))
        reg.register(NativeTool("remove", "Take an object off the floor.", [
            ToolParameter("index", "integer", "Object index from show()")], handler=self._t_remove))
        reg.register(NativeTool("show", "Show the current layout.", [], handler=self._t_show))
        reg.register(NativeTool("trial", "Run the robot through the current layout on probe seeds and report each "
                                "run: whether it fell, when and where, and what touched each object.", [],
                                handler=self._t_trial,
                                budget_message="No trials left for this task: submit your best layout."))
        reg.register(NativeTool("submit", "Submit the current layout for grading on hidden runs. Ends the task.", [],
                                handler=self._t_submit))
        return reg

    def _t_catalogue(self) -> str:
        sc = self._scenario(self._state())
        return describe(sc.items) + "\n" + rules(sc)

    def _t_footfalls(self) -> str:
        return footfall_map(self._scenario(self._state()), self._evaluator)

    def _layout(self, state) -> str:
        course = self._course(state)
        if not course:
            return "The floor is empty."
        mass = sum(ITEMS[p.item].mass for p in course if not ITEMS[p.item].fixed)
        rows = [f"{i}: {p.item} at x={p.x:.3f} y={p.y:.3f} yaw={p.yaw:.0f}" for i, p in enumerate(course)]
        return "Layout:\n" + "\n".join(rows) + f"\nMovable mass {mass:g} kg."

    def _t_place(self, item: str, x: float, y: float, yaw: float = 0.0) -> str:
        state = self._state()
        sc, course = self._scenario(state), self._course(state)
        p = Placement(str(item), float(x), float(y), float(yaw or 0.0))
        err = check_one(p, sc, course)
        if err:
            raise ValueError(err)
        state["course"].append(p.as_dict())
        return f"Placed object {len(course)}.\n" + self._layout(state)

    def _index(self, state, index) -> int:
        i = int(index)
        if not 0 <= i < len(state["course"]):
            raise ValueError(f"no object {index}; the layout has {len(state['course'])}")
        return i

    def _t_move(self, index: int, x: float, y: float, yaw: float | None = None) -> str:
        state = self._state()
        i = self._index(state, index)
        sc, course = self._scenario(state), self._course(state)
        old = course[i]
        p = Placement(old.item, float(x), float(y), old.yaw if yaw is None else float(yaw))
        err = check_one(p, sc, course[:i] + course[i + 1:])
        if err:
            raise ValueError(err)
        state["course"][i] = p.as_dict()
        return f"Moved object {i}.\n" + self._layout(state)

    def _t_remove(self, index: int) -> str:
        state = self._state()
        i = self._index(state, index)
        state["course"].pop(i)
        return f"Removed object {i}.\n" + self._layout(state)

    def _t_show(self) -> str:
        return self._layout(self._state())

    def _t_trial(self) -> str:
        state = self._state()
        sc, course = self._scenario(state), self._course(state)
        if not course:
            raise ValueError("place at least one object before a trial")
        k = state["trials"]
        state["trials"] = k + 1
        rs = self._evaluator.run(jobs_for(course, sc, f"probe{k}", sc.n_probe, self.contact_model))
        falls = sum(r["fell"] for r in rs)
        state["probe_falls"].append(falls / len(rs))
        return telemetry(rs, course)

    def _t_submit(self) -> str:
        state = self._state()
        state["submitted"] = True
        return f"Submitted {len(state['course'])} object(s) for grading."

    # ------------------------------------------------------------------ episode flow

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        out = super()._step_single(trajectory, action, context)
        state = trajectory.info.get(STATE, {})
        if state.get("submitted") and not out.done:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = json.dumps({"objects": state["course"]})
            return StepOutcome(trajectory=out.trajectory, reward=out.reward, done=True, truncated=False,
                               info=out.info)
        return out

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        state = trajectory.info.get(STATE)
        return json.dumps({"objects": state["course"]}) if state else None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """Fall rate over hidden seeds. A layout counts once the episode completes: by submit(), or by a final text
        reply. An episode cut at max_turns grades 0, so the policy learns to submit."""
        state = trajectory.info.get(STATE)
        if not state or not trajectory.info.get(COMPLETED_KEY) or not state["course"]:
            return EpisodeGrade(0.0, {"economy": 0.0})
        sc, course = self._scenario(state), self._course(state)
        g = grade(course, sc, self._evaluator, n=self.n_grade or sc.n_grade, contact_model=self.contact_model)
        state["grade"] = g.as_dict()
        spare = 1.0 - len(course) / max(sc.max_objects, 1)
        economy = self.economy_weight * g.fall_rate * spare
        return EpisodeGrade(float(g.fall_rate), {"economy": float(economy)})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        m = dict(super().rollout_metrics(trajectory))
        state = trajectory.info.get(STATE) or {}
        m["tripwire/objects"] = float(len(state.get("course", [])))
        m["tripwire/trials"] = float(state.get("trials", 0))
        m["tripwire/submitted"] = float(bool(state.get("submitted")))
        if state.get("grade"):
            m["tripwire/fall_rate"] = float(state["grade"]["fall_rate"])
        if state.get("probe_falls"):
            m["tripwire/last_probe_fall_rate"] = float(state["probe_falls"][-1])
        return m


def build_tripwire_environment(**env_config) -> TripwireEnvironment:
    return TripwireEnvironment(**env_config)


def register():
    """Register ``environment_type: tripwire`` in this process (eval scripts; see the module docstring for runs)."""
    from halo.environments.registry import register_environment

    register_environment("tripwire", lambda c: build_tripwire_environment(**c))
