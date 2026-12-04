"""Standalone agent: Claude drives the robot through the harness tools (Claude API, manual tool loop).

Usage:
  llm2real agent --task well_plate               # task from prompts/tasks/well_plate.md
  llm2real agent --task "open the left gripper"  # free-form instruction
  llm2real agent --sim --task well_plate         # in-process simulator, no robot needed

Credentials: `ant auth login` or ANTHROPIC_API_KEY. Every step is logged to runs/<timestamp>/.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

from llm2real import PROJECT_ROOT
from llm2real.client import DEFAULT_URL, RemoteExecutor
from llm2real.config import load_profile
from llm2real.tools import MOTION_TOOLS, TOOLS, Executor

#: Models that accept the server-side refusal fallback (see Claude API docs).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}


def system_prompt(assets: Path) -> str:
    text = (PROJECT_ROOT / "prompts" / "system.md").read_text()
    try:
        profile = load_profile(assets)
    except FileNotFoundError:
        return text
    g = profile["gripper"]
    facts = [
        "\n## Facts from the teleop dataset",
        f"Task demonstrated: {profile['dataset']['task']}",
        f"Gripper left: open {g['left']['open']}, grasp command {g['left']['grasp_command']}, "
        f"stalls on the plate at {g['left']['holding_position']} (closing = decreasing).",
        f"Gripper right: open {g['right']['open']}, grasp command {g['right']['grasp_command']}, "
        f"stalls on the plate at {g['right']['holding_position']} (closing = increasing).",
        "Keyframe timing in the demos (s): "
        + ", ".join(f"{k} {v['mean_s']}" for k, v in profile["keyframe_timing"].items()),
        "Named poses: " + ", ".join(profile["poses"]),
        "Recorded motions: " + ", ".join(profile.get("motions", {})),
    ]
    return text + "\n".join(facts)


def load_task(task: str) -> str:
    path = PROJECT_ROOT / "prompts" / "tasks" / f"{task}.md"
    return path.read_text() if path.exists() else task


def tool_result_content(result, log_dir: Path, step: int) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": result.text}]
    for name, data in result.images:
        (log_dir / f"{step:04d}_{name}.jpg").write_bytes(data)
        content.append({"type": "text", "text": f"[camera: {name}]"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(data).decode()}})
    return content


def run(executor: Executor, task: str, *, model: str, effort: str, max_steps: int, step: bool,
        interactive: bool, assets: Path) -> None:
    import anthropic

    client = anthropic.Anthropic()
    log_dir = PROJECT_ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / "transcript.jsonl").open("a")
    print(f"Logging to {log_dir}")

    system = system_prompt(assets)
    messages: list[dict] = [{"role": "user", "content": load_task(task)}]
    kwargs: dict = {}
    create = client.messages.create
    if model in FALLBACK_MODELS:
        create = client.beta.messages.create
        kwargs = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    n_tool = 0
    for _ in range(max_steps):
        response = create(
            model=model,
            max_tokens=16000,
            system=system,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
            **kwargs,
        )
        log.write(json.dumps({"role": "assistant", "stop_reason": response.stop_reason,
                              "usage": response.usage.model_dump(),
                              "content": [b.model_dump() for b in response.content]}) + "\n")
        log.flush()
        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"\nClaude: {block.text}")

        if response.stop_reason == "refusal":
            print("\nThe model declined to continue (refusal). Stopping.")
            return
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason in ("end_turn", "max_tokens"):
            if response.stop_reason == "max_tokens":
                print("\n(response hit max_tokens)")
            if not interactive:
                return
            follow_up = input("\nYou (empty to quit): ").strip()
            if not follow_up:
                return
            messages.append({"role": "user", "content": follow_up})
            continue

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            n_tool += 1
            print(f"\n[{n_tool}] {block.name} {json.dumps(block.input)}")
            if step and block.name in MOTION_TOOLS:
                answer = input("    execute? [Y/n/q] ").strip().lower()
                if answer == "q":
                    print("Quit by operator.")
                    return
                if answer == "n":
                    note = input("    note for Claude (optional): ").strip()
                    results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                    "content": "Operator declined this action. " + note})
                    continue
            result = executor.call(block.name, block.input)
            print("    " + result.text.replace("\n", "\n    "))
            log.write(json.dumps({"tool": block.name, "input": block.input, "result": result.text,
                                  "is_error": result.is_error, "images": [n for n, _ in result.images]}) + "\n")
            log.flush()
            results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": result.is_error,
                            "content": tool_result_content(result, log_dir, n_tool)})
        messages.append({"role": "user", "content": results})
    print(f"\nStopped after {max_steps} model turns (--max-steps).")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="task name in prompts/tasks/ or a free-form instruction")
    ap.add_argument("--url", default=DEFAULT_URL, help="harness server URL")
    ap.add_argument("--sim", action="store_true", help="use an in-process simulated harness")
    ap.add_argument("--model", default="claude-opus-5-5",
                    help="Claude model id (e.g. claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-steps", type=int, default=200, help="max model turns")
    ap.add_argument("--step", action="store_true", help="ask before executing each motion tool")
    ap.add_argument("--no-interactive", action="store_true", help="exit when Claude ends its turn")
    args = ap.parse_args(argv)

    from llm2real.config import load_config

    cfg = load_config(robot={"backend": "sim"} if args.sim else {})
    if args.sim:
        from llm2real.server import build_harness
        from llm2real.tools import LocalExecutor

        harness = build_harness(cfg)
        harness.connect()
        executor: Executor = LocalExecutor(harness)
    else:
        executor = RemoteExecutor(args.url)
    try:
        run(executor, args.task, model=args.model, effort=args.effort, max_steps=args.max_steps,
            step=args.step, interactive=not args.no_interactive, assets=Path(cfg["assets"]))
    except KeyboardInterrupt:
        print("\nInterrupted; sending stop to the robot.")
        executor.call("stop", {})


if __name__ == "__main__":
    main()
