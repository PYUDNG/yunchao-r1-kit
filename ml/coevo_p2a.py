"""Pure planning helpers for the P2-A matched coevolution comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_KIND = "r1-coevolution-p2a-v1"


def load_protocol(path: Path | str) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("protocol") != PROTOCOL_KIND:
        raise ValueError("不是已预登记的 P2-A 因果对照协议")
    founders = protocol["founders"]
    if [row["id"] for row in founders] != ["L0", "L1", "L2", "L3"]:
        raise ValueError("祖先必须固定为 L0~L3")
    if len({row["sha256"] for row in founders}) != 4:
        raise ValueError("四个祖先必须是不同的冻结权重")
    training = protocol["training"]
    if training["replicates"] != [0, 1]:
        raise ValueError("本预登记固定为两个完整训练重复种子")
    if training["generations"] != [1, 2, 3] or training["shared_generation"] != 1:
        raise ValueError("本预登记固定为共享G1、之后分叉到G2/G3")
    expected = {
        "iterations_per_generation": 24,
        "games_per_iteration": 48,
        "selfplay_fraction": 0.4,
        "workers_per_lineage": 8,
        "threads_per_lineage": 2,
        "temperature": 1.0,
        "learning_rate": 0.0001,
        "epochs": 3,
        "minibatch": 256,
    }
    for key, value in expected.items():
        if training[key] != value:
            raise ValueError(f"训练预算/配方与预登记不一致：{key}")
    if len(protocol["confirmation"]["opponents"]) != 6:
        raise ValueError("确认集固定为六只外部对手")
    return protocol


def seed_for(
    protocol: dict[str, Any], replicate: int, lineage: int, generation: int
) -> int:
    training = protocol["training"]
    if replicate not in training["replicates"]:
        raise ValueError(f"未预登记的重复种子 {replicate}")
    if lineage not in range(4) or generation not in training["generations"]:
        raise ValueError("谱系或代次超出预登记范围")
    return int(
        training["seed_base"]
        + training["seed_replicate_stride"] * replicate
        + training["seed_lineage_stride"] * lineage
        + training["seed_generation_stride"] * generation
    )


def founder_ref(lineage: int) -> str:
    return f"founder:L{lineage}"


def run_ref(role: str, replicate: int, generation: int, lineage: int) -> str:
    return f"run:{role}-r{replicate}-g{generation}-L{lineage}"


def plan_runs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Returns the complete 40-run plan in deterministic execution order.

    Shared G1 is trained once per replicate and reused as the common start of
    both arms.  Treatment peers refresh each generation.  Static-control peers
    always remain the other original founders.
    """
    training = protocol["training"]
    runs: list[dict[str, Any]] = []

    def add(
        role: str,
        replicate: int,
        generation: int,
        lineage: int,
        parent: str,
        opponents: list[str],
    ) -> None:
        runs.append(
            {
                "id": f"{role}-r{replicate}-g{generation}-L{lineage}",
                "name": f"r1-p2a-{role}-r{replicate}-g{generation}-L{lineage}",
                "role": role,
                "replicate": replicate,
                "generation": generation,
                "lineage": lineage,
                "seed": seed_for(protocol, replicate, lineage, generation),
                "parent_ref": parent,
                "opponent_refs": opponents,
                "output_rel": Path("runs")
                / role
                / f"r{replicate}"
                / f"g{generation}"
                / f"L{lineage}",
            }
        )

    for replicate in training["replicates"]:
        # G1 is the common, pre-branch diversification from the four G0 founders.
        for lineage in range(4):
            add(
                "shared",
                replicate,
                1,
                lineage,
                founder_ref(lineage),
                [founder_ref(other) for other in range(4) if other != lineage],
            )

        # Treatment continues against the previous generation's other lineages.
        # Static control starts from the same G1 checkpoint and seed, but keeps
        # the three original founders as frozen opponents in G2 and G3.
        for generation in (2, 3):
            for lineage in range(4):
                if generation == 2:
                    parent = run_ref("shared", replicate, 1, lineage)
                    peer_role = "shared"
                    peer_generation = 1
                else:
                    parent = run_ref("treatment", replicate, generation - 1, lineage)
                    peer_role = "treatment"
                    peer_generation = generation - 1
                opponents = [
                    run_ref(peer_role, replicate, peer_generation, other)
                    for other in range(4)
                    if other != lineage
                ]
                add("treatment", replicate, generation, lineage, parent, opponents)
            for lineage in range(4):
                if generation == 2:
                    parent = run_ref("shared", replicate, 1, lineage)
                else:
                    parent = run_ref("static", replicate, generation - 1, lineage)
                opponents = [
                    founder_ref(other) for other in range(4) if other != lineage
                ]
                add("static", replicate, generation, lineage, parent, opponents)
    return runs


def validate_plan(protocol: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    training = protocol["training"]
    by_id = {run["id"]: run for run in runs}
    if len(by_id) != len(runs):
        raise ValueError("run id 不唯一")
    if len(runs) != 40:
        raise ValueError(f"应为40个训练段，得到{len(runs)}")
    expected_seeds = {
        (replicate, lineage, generation): seed_for(
            protocol, replicate, lineage, generation
        )
        for replicate in training["replicates"]
        for lineage in range(4)
        for generation in training["generations"]
    }
    if len(set(expected_seeds.values())) != len(expected_seeds):
        raise ValueError("(重复种子, 谱系, 代次)应映射到唯一训练种子")

    for run in runs:
        if run["seed"] != expected_seeds[
            (int(run["replicate"]), int(run["lineage"]), int(run["generation"]))
        ]:
            raise ValueError("运行段种子与预登记公式不一致")
        lineage = int(run["lineage"])
        position = int(run["generation"])
        refs = [run["parent_ref"], *run["opponent_refs"]]
        for ref in refs:
            if ref.startswith("founder:"):
                if int(ref.split("L", 1)[1]) not in range(4):
                    raise ValueError(f"未知 founder ref：{ref}")
            elif ref.startswith("run:"):
                if ref.split(":", 1)[1] not in by_id:
                    raise ValueError(f"未知 run ref：{ref}")
            else:
                raise ValueError(f"无法识别引用：{ref}")
        if run["parent_ref"] in run["opponent_refs"]:
            raise ValueError("自博弈走的是另一采集通道，不能把父代混入冻结对手")
        expected_opponents = 3
        if len(run["opponent_refs"]) != expected_opponents:
            raise ValueError("每个训练段必须恰有三个冻结同伴")
        if lineage in [
            by_id[ref.split(":", 1)[1]]["lineage"]
            for ref in run["opponent_refs"]
            if ref.startswith("run:")
        ]:
            raise ValueError("同代对手不能包含自己")

        if run["role"] == "shared":
            if run["generation"] != 1:
                raise ValueError("共享段只在G1")
            if run["parent_ref"] != founder_ref(lineage):
                raise ValueError("共享G1必须从自己的G0开始")
            if run["opponent_refs"] != [
                founder_ref(other) for other in range(4) if other != lineage
            ]:
                raise ValueError("共享G1对手必须是另外三个G0")
        elif run["role"] == "treatment":
            if run["generation"] not in (2, 3):
                raise ValueError("处理组只包括G2/G3")
            if run["generation"] == 2:
                if run["parent_ref"] != run_ref("shared", run["replicate"], 1, lineage):
                    raise ValueError("处理组G2父代必须是共享G1")
                expected = [
                    run_ref("shared", run["replicate"], 1, other)
                    for other in range(4)
                    if other != lineage
                ]
            else:
                if run["parent_ref"] != run_ref("treatment", run["replicate"], 2, lineage):
                    raise ValueError("处理组G3父代必须是同谱系处理组G2")
                expected = [
                    run_ref("treatment", run["replicate"], 2, other)
                    for other in range(4)
                    if other != lineage
                ]
            if run["opponent_refs"] != expected:
                raise ValueError("处理组对手必须是上一代同重复种子的其他三条谱系")
        elif run["role"] == "static":
            if run["generation"] not in (2, 3):
                raise ValueError("静态对照只包括G2/G3")
            expected_parent = (
                run_ref("shared", run["replicate"], 1, lineage)
                if run["generation"] == 2
                else run_ref("static", run["replicate"], 2, lineage)
            )
            if run["parent_ref"] != expected_parent:
                raise ValueError("静态对照父代错误")
            if run["opponent_refs"] != [
                founder_ref(other) for other in range(4) if other != lineage
            ]:
                raise ValueError("静态对照对手必须始终固定为原始G0其他三只")
        else:
            raise ValueError(f"未知角色：{run['role']}")

    # The causal contrast must match seed, own lineage and available budget.
    for replicate in training["replicates"]:
        for lineage in range(4):
            treatment = [
                by_id[run_ref("treatment", replicate, g, lineage).split(":", 1)[1]]
                for g in (2, 3)
            ]
            static = [
                by_id[run_ref("static", replicate, g, lineage).split(":", 1)[1]]
                for g in (2, 3)
            ]
            shared = by_id[
                run_ref("shared", replicate, 1, lineage).split(":", 1)[1]
            ]
            for index, (left, right) in enumerate(zip(treatment, static)):
                if left["seed"] != right["seed"]:
                    raise ValueError("配对的训练种子不一致")
                if left["lineage"] != right["lineage"]:
                    raise ValueError("配对的祖先不一致")
                if left["generation"] != right["generation"]:
                    raise ValueError("配对的代次不一致")
                if index == 0 and left["parent_ref"] != right["parent_ref"]:
                    raise ValueError("两臂G2必须共享同一个G1父代")
                if index == 1 and left["parent_ref"] == right["parent_ref"]:
                    raise ValueError("两臂G3必须在G2之后分叉到各自父代")
            shared_ref = f"run:{shared['id']}"
            if treatment[0]["parent_ref"] != shared_ref or static[0]["parent_ref"] != shared_ref:
                raise ValueError("两臂G2都必须从同一份共享G1分叉")
            if treatment[1]["parent_ref"] == static[1]["parent_ref"]:
                raise ValueError("两臂G3的父代应在G2分叉")

    if sum(run["role"] == "shared" for run in runs) != 8:
        raise ValueError("应有8个共享G1训练段")
    if sum(run["role"] == "treatment" for run in runs) != 16:
        raise ValueError("应有16个处理组训练段")
    if sum(run["role"] == "static" for run in runs) != 16:
        raise ValueError("应有16个静态对照训练段")


def stage_groups(runs: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Groups four matching runs for one replicate/stage wave."""
    keys: list[tuple[int, int, str]] = []
    for run in runs:
        key = (int(run["replicate"]), int(run["generation"]), str(run["role"]))
        if key not in keys:
            keys.append(key)
    return [[run for run in runs if (run["replicate"], run["generation"], run["role"]) == key] for key in keys]


def final_candidates(protocol: dict[str, Any]) -> list[dict[str, str]]:
    """The 16 pre-registered terminal models, in paired-block order."""
    candidates: list[dict[str, str]] = []
    for replicate in protocol["training"]["replicates"]:
        for lineage in range(4):
            for role, short in (("treatment", "T"), ("static", "S")):
                candidates.append(
                    {
                        "id": f"{short}-r{replicate}-L{lineage}",
                        "run_id": f"{role}-r{replicate}-g3-L{lineage}",
                        "role": role,
                        "replicate": str(replicate),
                        "lineage": str(lineage),
                    }
                )
    return candidates


def paired_blocks(protocol: dict[str, Any]) -> list[dict[str, str]]:
    blocks = []
    for replicate in protocol["training"]["replicates"]:
        for lineage in range(4):
            blocks.append(
                {
                    "id": f"r{replicate}-L{lineage}",
                    "replicate": str(replicate),
                    "lineage": str(lineage),
                    "treatment": f"treatment-r{replicate}-g3-L{lineage}",
                    "static": f"static-r{replicate}-g3-L{lineage}",
                }
            )
    return blocks


def training_games(protocol: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, int]:
    training = protocol["training"]
    per_run = int(training["iterations_per_generation"]) * int(training["games_per_iteration"])
    by_role = {
        role: sum(run["role"] == role for run in runs) * per_run
        for role in ("shared", "treatment", "static")
    }
    return {
        "per_run": per_run,
        "per_terminal_lineage": per_run * 3,
        "shared": by_role["shared"],
        "treatment_specific": by_role["treatment"],
        "static_specific": by_role["static"],
        "total": sum(by_role.values()),
        "runs": len(runs),
    }


def check_confirm_is_disjoint(protocol: dict[str, Any]) -> None:
    confirm = protocol["confirmation"]
    hashes = [row["sha256"] for row in confirm["opponents"]]
    if len(hashes) != len(set(hashes)):
        raise ValueError("确认对手哈希重复")
    denied = {row["sha256"] for row in protocol["founders"]}
    if denied & set(hashes):
        raise ValueError("确认对手不能是P2-A创始祖先")
    # The previous P1a stress panel is development data; confirmation models
    # and seed prefixes must not reuse it.
    previous = json.loads(
        (ROOT / "experiments" / "r1-coevolution-stress-v1.json").read_text(
            encoding="utf-8"
        )
    )
    used = {
        row["sha256"]
        for row in [
            previous["baseline"],
            *previous["candidates"],
            *previous["opponents"],
        ]
    }
    if used & set(hashes):
        raise ValueError("确认对手与先前P1a压力测试的模型重合")
    if confirm["seed_prefix_duel"].startswith(previous["duel"]["seed_prefix"]):
        raise ValueError("确认种子前缀不能复用先前压力测试")
    if confirm["seed_prefix_mixed"].startswith(previous["mixed"]["seed_prefix"]):
        raise ValueError("确认种子前缀不能复用先前压力测试")


def command_for_run(
    protocol: dict[str, Any],
    runs: list[dict[str, Any]],
    run: dict[str, Any],
    *,
    repo: Path,
    run_root: Path,
) -> list[str]:
    """Builds the exact CLI command used for one training segment."""
    by_id = {row["id"]: row for row in runs}
    founders = {row["id"]: row for row in protocol["founders"]}

    def path_for(ref: str) -> str:
        if ref.startswith("founder:"):
            return (repo / founders[ref.split(":", 1)[1]]["path"]).as_posix()
        parent_run = by_id[ref.split(":", 1)[1]]
        return (run_root / parent_run["output_rel"] / "latest.pt").as_posix()

    training = protocol["training"]
    output_dir = run_root / run["output_rel"]
    return [
        "/root/miniconda3/bin/python",
        "scripts/r1_coevo_train.py",
        "--name",
        run["name"],
        "--parent",
        path_for(run["parent_ref"]),
        "--opponents",
        *[path_for(ref) for ref in run["opponent_refs"]],
        "--output-dir",
        output_dir.as_posix(),
        "--lineage",
        str(run["lineage"]),
        "--generation",
        str(run["generation"]),
        "--seed",
        str(run["seed"]),
        "--iterations",
        str(training["iterations_per_generation"]),
        "--games-per-iteration",
        str(training["games_per_iteration"]),
        "--selfplay-fraction",
        str(training["selfplay_fraction"]),
        "--workers",
        str(training["workers_per_lineage"]),
        "--threads",
        str(training["threads_per_lineage"]),
        "--temperature",
        str(training["temperature"]),
        "--learning-rate",
        str(training["learning_rate"]),
        "--epochs",
        str(training["epochs"]),
        "--minibatch",
        str(training["minibatch"]),
    ]
