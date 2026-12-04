"""Analyze a LeRobot v3 teleop dataset of the bimanual OpenArm and derive harness assets.

Produces, in ``--out`` (default ``assets/``):

* ``profile.json``     - workspace ranges, gripper values, phase timing, named poses
* ``motions/*.npz``    - recorded action trajectories per phase (from the most typical episode)
* ``reference/*.jpg``  - camera frames at each keyframe (needs ffmpeg + ``--videos``)

Usage::

    llm2real analyze --repo rhecker/well-plate-handling-prototype --videos
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from llm2real.constants import ALL_JOINTS, ARMS, JOINTS, N_ARM

FPS = 30

# Keyframes in task order. Each is (name, description).
KEYFRAMES: list[tuple[str, str]] = [
    ("home", "start of the episode, both arms at rest"),
    ("hotel_grasp", "left gripper closes on the plate in the hotel"),
    ("transfer_left_release", "left arm has set the plate upright in the open right gripper and opens"),
    ("transfer_right_grasp", "right gripper closes on the plate (stalls on it)"),
    ("device_release", "right gripper opens; plate placed in the imaging device"),
    ("retrieve_right_grasp", "after closing/opening the lid, right gripper closes on the plate in the device"),
    ("table_right_release", "right arm has put the plate down on the table and opens"),
    ("return_left_grasp", "left gripper closes on the plate lying on the table"),
    ("hotel_release", "left gripper opens; plate back in the hotel"),
    ("end", "end of the episode"),
]
#: Extra "approach" poses taken this many seconds before a keyframe.
APPROACH = {"hotel_grasp": 1.0, "device_release": 1.5, "return_left_grasp": 1.0, "hotel_release": 1.0}


def _runs(mask: np.ndarray, min_len: int, merge_gap: int) -> list[tuple[int, int]]:
    """(start, end) index pairs of True runs, merging short gaps and dropping short runs."""
    runs: list[list[int]] = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if runs and i - runs[-1][1] <= merge_gap:
                runs[-1][1] = j - 1
            else:
                runs.append([i, j - 1])
            i = j
        else:
            i += 1
    return [(a, b) for a, b in runs if b - a + 1 >= min_len]


def find_keyframes(action: np.ndarray, grip: dict) -> dict[str, int] | None:
    """Locate keyframe indices in one episode from the commanded gripper signal.

    Uses the *action* (leader) gripper, because the follower state stalls on the plate
    and barely moves for the right gripper (open -42, stalls at about -39 on the plate).
    """
    li, ri = N_ARM - 1, 2 * N_ARM - 1
    l_closed = _runs(action[:, li] < grip["left"]["closed_threshold"], 9, 21)
    r_closed = _runs(action[:, ri] > grip["right"]["closed_threshold"], 9, 21)
    if len(l_closed) < 2 or len(r_closed) < 2:
        return None
    k = {"home": 0, "end": len(action) - 1}
    k["hotel_grasp"], k["transfer_left_release"] = l_closed[0]
    # The plate is never held by both grippers: each transfer is sequential.
    carry = next((r for r in r_closed if r[0] > k["transfer_left_release"]), None)
    if carry is None:
        return None
    k["transfer_right_grasp"], k["device_release"] = carry
    later_l = [r for r in l_closed if r[0] > k["device_release"]]
    if not later_l:
        return None
    k["return_left_grasp"], k["hotel_release"] = later_l[0][0], later_l[-1][1]
    # Lid handling also closes the right gripper; the retrieval is the last right
    # closure that ends before the left arm picks the plate up from the table.
    retrieve = [r for r in r_closed if k["device_release"] < r[0] and r[1] < k["return_left_grasp"]]
    if not retrieve:
        return None
    k["retrieve_right_grasp"], k["table_right_release"] = retrieve[-1]
    order = [name for name, _ in KEYFRAMES]
    if [k[n] for n in order] != sorted(k[n] for n in order):
        return None
    return k


def download(repo: str, dest: Path) -> Path:
    """Download metadata and tabular data (small); videos are fetched per file on demand."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest, allow_patterns=["meta/**", "data/**"])
    return dest


def fetch_file(repo: str | None, root: Path, rel: str) -> Path | None:
    path = root / rel
    if path.exists() or repo is None:
        return path if path.exists() else None
    from huggingface_hub import hf_hub_download

    print(f"  downloading {rel} ...")
    return Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=rel, local_dir=root))


def load(root: Path):
    import pandas as pd

    info = json.loads((root / "meta/info.json").read_text())
    data = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/*/*.parquet"))))
    eps = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))))
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    return info, data, eps.reset_index(drop=True), tasks


def gripper_profile(state: np.ndarray, action: np.ndarray) -> dict:
    """Open / grasp values per gripper, derived from leader commands vs follower state."""
    out = {}
    for arm, idx in (("left", N_ARM - 1), ("right", 2 * N_ARM - 1)):
        s, a = state[:, idx], action[:, idx]
        open_val = float(np.median(a[np.abs(a - np.percentile(a, 50)) < 2.0]))
        # Closing direction is towards 0 on both sides (see constants.HARD_LIMITS).
        sign = -1.0 if open_val > 0 else 1.0
        # Holding: the leader commanded well past the follower, which stalled on the plate.
        squeeze = sign * (a - s)
        holding = squeeze > 6.0
        out[arm] = {
            "open": round(open_val, 1),
            "grasp_command": round(float(np.median(a[holding])), 1),
            "holding_position": round(float(np.median(s[holding])), 1),
            "closing_direction": "decreasing" if sign < 0 else "increasing",
            "closed_threshold": round(open_val + sign * 10.0, 1),
        }
    return out


def extract_frames(root: Path, info: dict, ep_row, t_s: float, out: Path, stem: str,
                   repo: str | None = None) -> list[str]:
    if shutil.which("ffmpeg") is None:
        return []
    written = []
    for key in info["features"]:
        if not key.startswith("observation.images."):
            continue
        cam = key.rsplit(".", 1)[-1]
        chunk, fidx = int(ep_row[f"videos/{key}/chunk_index"]), int(ep_row[f"videos/{key}/file_index"])
        video = fetch_file(repo, root, info["video_path"].format(video_key=key, chunk_index=chunk, file_index=fidx))
        if video is None:
            continue
        ts = float(ep_row[f"videos/{key}/from_timestamp"]) + t_s
        dst = out / f"{stem}_{cam}.jpg"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{ts:.3f}", "-i", str(video),
             "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "4", str(dst)],
            check=True,
        )
        written.append(dst.name)
    return written


def analyze(root: Path, out: Path, repo: str | None = None, videos: bool = False) -> dict:
    info, data, eps, tasks = load(root)
    names = list(info["features"]["action"]["names"])
    expected = [n.replace(".pos", "") for n in names]
    if expected != list(ALL_JOINTS):
        raise SystemExit(f"Unexpected joint layout {expected}; expected {list(ALL_JOINTS)}")

    state_all = np.stack(data["observation.state"].to_numpy()).astype(np.float64)
    action_all = np.stack(data["action"].to_numpy()).astype(np.float64)
    grip = gripper_profile(state_all, action_all)

    per_ep = {}
    for ep in sorted(data["episode_index"].unique()):
        sel = (data["episode_index"] == ep).to_numpy()
        s, a = state_all[sel], action_all[sel]
        k = find_keyframes(a, grip)
        per_ep[int(ep)] = {"state": s, "action": a, "keys": k}
    good = {e: v for e, v in per_ep.items() if v["keys"] is not None}
    if not good:
        raise SystemExit("Could not segment any episode")

    # Named poses: median follower state across episodes at each keyframe.
    poses, spread, timing = {}, {}, {}
    for name, desc in KEYFRAMES:
        pts = np.stack([v["state"][v["keys"][name]] for v in good.values()])
        ts = np.array([v["keys"][name] / FPS for v in good.values()])
        poses[name] = {"description": desc, "joints": np.round(np.median(pts, 0), 1).tolist()}
        spread[name] = np.round(pts.std(0), 1).tolist()
        timing[name] = {"mean_s": round(float(ts.mean()), 1), "std_s": round(float(ts.std()), 1)}
        if name in APPROACH:
            off = int(APPROACH[name] * FPS)
            pts = np.stack([v["state"][max(0, v["keys"][name] - off)] for v in good.values()])
            poses[f"{name}_approach"] = {
                "description": f"{APPROACH[name]:.1f} s before: {desc}",
                "joints": np.round(np.median(pts, 0), 1).tolist(),
            }
            spread[f"{name}_approach"] = np.round(pts.std(0), 1).tolist()

    # Most typical episode: keyframe poses closest to the medians.
    def dist(v):
        return sum(np.abs(v["state"][v["keys"][n]] - poses[n]["joints"]).mean() for n, _ in KEYFRAMES)

    medoid = min(good, key=lambda e: dist(good[e]))
    # A real pose (not a median) that every recorded motion of the medoid episode starts from.
    poses["start"] = {
        "description": f"first frame of demo episode {medoid}, where the recorded motions start",
        "joints": np.round(good[medoid]["state"][0], 1).tolist(),
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "motions").mkdir(exist_ok=True)
    (out / "reference").mkdir(exist_ok=True)
    motions = {}
    order = [n for n, _ in KEYFRAMES]
    v = good[medoid]
    for a_name, b_name in zip(order[:-1], order[1:]):
        a, b = v["keys"][a_name], v["keys"][b_name]
        mname = f"{a_name}__to__{b_name}"
        np.savez_compressed(out / "motions" / f"{mname}.npz", action=v["action"][a : b + 1].astype(np.float32),
                            state=v["state"][a : b + 1].astype(np.float32), fps=FPS, episode=medoid)
        motions[mname] = {"frames": int(b - a + 1), "duration_s": round((b - a) / FPS, 2), "episode": medoid}

    refs = {}
    if videos:
        ep_row = eps[eps["episode_index"] == medoid].iloc[0]
        for name in order:
            refs[name] = extract_frames(root, info, ep_row, v["keys"][name] / FPS, out / "reference", name, repo)

    lo = np.percentile(state_all, 0.5, axis=0)
    hi = np.percentile(state_all, 99.5, axis=0)
    profile = {
        "dataset": {
            "repo": repo or str(root),
            "task": str(tasks.index[0]) if len(tasks.index) else "",
            "robot_type": info.get("robot_type"),
            "fps": info["fps"],
            "episodes": int(info["total_episodes"]),
            "segmented_episodes": len(good),
            "medoid_episode": medoid,
            "cameras": [k.rsplit(".", 1)[-1] for k in info["features"] if k.startswith("observation.images.")],
        },
        "joint_names": list(ALL_JOINTS),
        "workspace": {
            arm: {j: [round(float(lo[i]), 1), round(float(hi[i]), 1)]
                  for i, j in ((ARMS.index(arm) * N_ARM + n, j) for n, j in enumerate(JOINTS))}
            for arm in ARMS
        },
        "gripper": grip,
        "keyframe_timing": timing,
        "poses": poses,
        "pose_spread_deg": spread,
        "motions": motions,
        "reference_frames": refs,
    }
    (out / "profile.json").write_text(json.dumps(profile, indent=2))
    return profile


def print_summary(p: dict) -> None:
    d = p["dataset"]
    print(f"Task: {d['task']}")
    print(f"Episodes: {d['episodes']} ({d['segmented_episodes']} segmented), medoid episode {d['medoid_episode']}")
    print("\nGrippers:")
    for arm, g in p["gripper"].items():
        print(f"  {arm:5s} open {g['open']:6.1f}  grasp command {g['grasp_command']:6.1f}  "
              f"stalls on plate at {g['holding_position']:6.1f}  (closes {g['closing_direction']})")
    print("\nKeyframes (mean ± std over episodes, joint spread = mean std over arm joints):")
    for name, t in p["keyframe_timing"].items():
        sp = np.array(p["pose_spread_deg"][name])
        print(f"  {name:24s} t={t['mean_s']:5.1f} ± {t['std_s']:4.1f}s   spread L {sp[:7].mean():4.1f}°  R {sp[8:15].mean():4.1f}°")
    print(f"\nMotions: {len(p['motions'])}; reference frames: {sum(len(v) for v in p['reference_frames'].values())}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="rhecker/well-plate-handling-prototype", help="Hugging Face dataset id")
    ap.add_argument("--local", type=Path, help="use an already downloaded dataset folder instead of --repo")
    ap.add_argument("--cache", type=Path, default=Path("data"), help="download folder (default: ./data)")
    ap.add_argument("--videos", action="store_true",
                    help="extract reference frames (downloads only the video files of one episode, ~600 MB)")
    ap.add_argument("--out", type=Path, default=Path("assets"))
    args = ap.parse_args(argv)
    repo = None if args.local else args.repo
    root = args.local or download(args.repo, args.cache / args.repo.replace("/", "__"))
    print_summary(analyze(root, args.out, repo=repo, videos=args.videos))


if __name__ == "__main__":
    main()
