#!/usr/bin/env python3
"""Two-team round-robin evaluator for Battle-Zones TorchScript policies.

This evaluates multiple policies against each other. It does not change the
underlying environment into a multi-team game.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Protocol

import numpy as np


class Policy(Protocol):
    def act(self, obs: np.ndarray) -> np.ndarray: ...


class RandomPolicy:
    def __init__(self, n_actions: int, seed: int):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.integers(0, self.n_actions, size=len(obs))


class TorchScriptPolicy:
    def __init__(self, path: str, device: str = "cpu", deterministic: bool = True):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but Apple MPS is unavailable")
        self.torch = torch
        self.device = torch.device(device)
        self.model = torch.jit.load(path, map_location=self.device).eval()
        self.deterministic = deterministic

    def act(self, obs: np.ndarray) -> np.ndarray:
        if not len(obs):
            return np.zeros(0, dtype=np.int64)
        with self.torch.no_grad():
            logits = self.model(self.torch.as_tensor(obs, dtype=self.torch.float32,
                                                     device=self.device))
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            if self.deterministic:
                actions = logits.argmax(-1)
            else:
                actions = self.torch.distributions.Categorical(logits=logits).sample()
        return actions.cpu().numpy()


def _map_size_for_agents(agents_per_team: int) -> int:
    side_count = int(np.sqrt(agents_per_team))
    if side_count * side_count != agents_per_team or side_count < 4:
        raise ValueError("agents_per_team must be a square number >= 16 (16, 25, 36, ...)")
    # Match Battle-Zones' placement formula and choose the smallest map size
    # that leaves exactly side_count valid spawn positions on each axis.
    for map_size in range(20, 5 * side_count + 20):
        side = int(np.sqrt(map_size * map_size * 0.04)) * 2
        center = (map_size - 1) // 2
        xs = range(center - 2 - side, center - 2, 2)
        start_y = (map_size - side) // 2
        ys = range(start_y, start_y + side, 2)
        positions = [(x, y) for x in xs for y in ys
                     if 0 < x < map_size - 1 and 0 < y < map_size - 1]
        if len(positions) == agents_per_team:
            return map_size
    raise ValueError(f"could not find a supported map size for {agents_per_team} agents")


def _team_names(env, prefix: str) -> list[str]:
    return [agent for agent in env.possible_agents if agent.startswith(prefix)]


def _stack_obs(obs: dict, names: list[str], live: set[str]) -> np.ndarray:
    result = np.zeros((len(names), 13, 13, 7), dtype=np.float32)
    for i, name in enumerate(names):
        if name in live:
            result[i] = obs[name]
    return result


def _episode(env, red: Policy, blue: Policy, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    red_names, blue_names = _team_names(env, "red"), _team_names(env, "blue")
    while env.agents:
        live = set(env.agents)
        red_actions = red.act(_stack_obs(obs, red_names, live))
        blue_actions = blue.act(_stack_obs(obs, blue_names, live))
        actions = {n: int(a) for n, a in zip(red_names, red_actions) if n in live}
        actions.update({n: int(a) for n, a in zip(blue_names, blue_actions) if n in live})
        obs, *_ = env.step(actions)
    return env.get_stats()


def _record_episode(env, red: Policy, blue: Policy, seed: int, path: str) -> dict:
    import battle_zones as bz

    obs, _ = env.reset(seed=seed)
    red_names, blue_names = _team_names(env, "red"), _team_names(env, "blue")
    frames = [bz.render_state(env.state(), cell=8)]
    while env.agents:
        live = set(env.agents)
        red_actions = red.act(_stack_obs(obs, red_names, live))
        blue_actions = blue.act(_stack_obs(obs, blue_names, live))
        actions = {n: int(a) for n, a in zip(red_names, red_actions) if n in live}
        actions.update({n: int(a) for n, a in zip(blue_names, blue_actions) if n in live})
        obs, *_ = env.step(actions)
        frames.append(bz.render_state(env.state(), cell=8))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    bz.save_gif(frames, path, fps=8)
    return env.get_stats()


def _summarize(episodes: list[dict], setting: str, red_name: str,
               blue_name: str, side: str) -> dict:
    first = episodes[0]
    red_wins = sum(e["winner"] == "red" for e in episodes)
    blue_wins = sum(e["winner"] == "blue" for e in episodes)
    draws = sum(e["winner"] == "draw" for e in episodes)
    red_kills = sum(e["red_kills"] for e in episodes)
    blue_kills = sum(e["blue_kills"] for e in episodes)
    red_deaths = sum(e["red_deaths"] for e in episodes)
    blue_deaths = sum(e["blue_deaths"] for e in episodes)
    n_red = first["n_red"] * len(episodes)
    n_blue = first["n_blue"] * len(episodes)
    return {
        "setting": setting, "red_policy": red_name, "blue_policy": blue_name,
        "red_policy_side": side, "episodes": len(episodes),
        "red_win_rate": red_wins / len(episodes),
        "blue_win_rate": blue_wins / len(episodes), "draw_rate": draws / len(episodes),
        "red_kill_pct": 100 * red_kills / max(1, n_blue),
        "blue_kill_pct": 100 * blue_kills / max(1, n_red),
        "red_death_pct": 100 * red_deaths / max(1, n_red),
        "blue_death_pct": 100 * blue_deaths / max(1, n_blue),
        "mean_length": float(np.mean([e["frames"] for e in episodes])),
    }


def round_robin(policies: dict[str, Policy], settings: list[str], episodes: int,
                seed: int, max_cycles: int = 500, swap_sides: bool = True,
                agents_per_team: int = 81) -> dict:
    import battle_zones as bz

    map_size = _map_size_for_agents(agents_per_team)
    rows = []
    for setting in settings:
        env = bz.parallel_env(setting, map_size=map_size, max_cycles=max_cycles)
        for (name_a, policy_a), (name_b, policy_b) in itertools.combinations(policies.items(), 2):
            for side, red, blue, red_name, blue_name in [
                ("red", policy_a, policy_b, name_a, name_b),
                *(([("blue", policy_b, policy_a, name_b, name_a)] if swap_sides else [])),
            ]:
                stats = [_episode(env, red, blue, seed + i) for i in range(episodes)]
                rows.append(_summarize(stats, setting, red_name, blue_name, side))
        env.close()
    return {"protocol": "two-team-round-robin", "episodes_per_pair_side": episodes,
            "agents_per_team": agents_per_team, "map_size": map_size,
            "seed": seed, "settings": settings, "policies": list(policies), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", action="append", default=[], metavar="NAME=PATH",
                        help="TorchScript policy; repeat to add entries (e.g. mappo=run.pt)")
    parser.add_argument("--random", action="store_true", help="include random policy")
    parser.add_argument("--settings", nargs="+", default=["easy", "hard"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--max-cycles", type=int, default=500)
    parser.add_argument("--agents-per-team", type=int, default=81,
                        help="equal agents per team; supported values are square numbers >= 16")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu",
                        help="policy inference device (mps is for supported Apple Silicon Macs)")
    parser.add_argument("--battle-zones-zip", help="ZIP containing battle_zones/ and setup.py")
    parser.add_argument("--sample-actions", action="store_true",
                        help="sample TorchScript actions; default is deterministic argmax")
    parser.add_argument("--render-match", nargs=2, metavar=("RED_POLICY", "BLUE_POLICY"),
                        help="also record one match as GIF, with the first policy on red")
    parser.add_argument("--render-setting", choices=["easy", "hard"], default="easy")
    parser.add_argument("--render-output", default="round_robin_combat.gif")
    parser.add_argument("--output", default="round_robin_results.json")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    if args.battle_zones_zip:
        archive = Path(args.battle_zones_zip).expanduser().resolve()
        if not archive.is_file():
            parser.error(f"Battle-Zones ZIP not found: {archive}")
        # Add the package source directly to Python's import path. This avoids
        # installing it or unpacking untrusted archive paths to the workspace.
        source_root = Path(tempfile.mkdtemp(prefix="battle_zones_src_"))
        with zipfile.ZipFile(archive) as zf:
            members = zf.namelist()
            roots = {Path(name).parts[0] for name in members if Path(name).parts}
            if "battle_zones/__init__.py" in members:
                package_root = ""
            else:
                candidates = [root for root in roots
                              if f"{root}/battle_zones/__init__.py" in members]
                if not candidates:
                    parser.error("ZIP must contain battle_zones/__init__.py")
                package_root = candidates[0] + "/"
            for name in members:
                member = Path(name)
                if member.is_absolute() or ".." in member.parts:
                    parser.error(f"unsafe path in ZIP: {name!r}")
                if not name.startswith(package_root):
                    continue
                relative = name[len(package_root):]
                if not relative:
                    continue
                target = source_root / relative
                if name.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(name) as src, target.open("wb") as dst:
                        dst.write(src.read())
        sys.path.insert(0, str(source_root))

    policies: dict[str, Policy] = {}
    for item in args.policy:
        if "=" not in item:
            parser.error(f"invalid --policy {item!r}; expected NAME=PATH")
        name, path = item.split("=", 1)
        if not name or name in policies or not Path(path).is_file():
            parser.error(f"policy name must be unique and file must exist: {item!r}")
        policies[name] = TorchScriptPolicy(path, args.device, not args.sample_actions)
    if args.random:
        import battle_zones as bz
        policies["random"] = RandomPolicy(bz.N_ACTIONS, args.seed)
    if len(policies) < 2:
        parser.error("provide at least two policies (use --policy and/or --random)")

    result = round_robin(policies, args.settings, args.episodes, args.seed,
                         args.max_cycles, agents_per_team=args.agents_per_team)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {len(result['rows'])} matchup rows to {output}")
    if args.render_match:
        red_name, blue_name = args.render_match
        if red_name not in policies or blue_name not in policies:
            parser.error("--render-match names must match supplied --policy names or 'random'")
        import battle_zones as bz
        env = bz.parallel_env(args.render_setting,
                              map_size=_map_size_for_agents(args.agents_per_team),
                              max_cycles=args.max_cycles)
        stats = _record_episode(env, policies[red_name], policies[blue_name],
                                args.seed, args.render_output)
        env.close()
        print(f"Saved combat GIF to {args.render_output} (winner: {stats['winner']})")


if __name__ == "__main__":
    main()
