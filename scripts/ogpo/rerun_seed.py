"""Re-launch an existing run with a different seed, replaying its saved flags.json exactly.

Every config value is taken from the source run's flags.json and passed to ogpo/main.py
as an explicit --section.key=value override, so neither script defaults nor shell
word-splitting can change the configuration. Only experiment.seed (and anything given
with --set) differs from the source run.

Usage (from the repo root):
  nohup .venv/bin/python scripts/ogpo/rerun_seed.py \
      exp/ogpo/OGPO/toolhang/tool_hang-ph-low_dim/th_flash_sbseed1 --seed 2 --device 0 \
      > th_flash_sb_s2.out &
  # add --dry to print the command and the target directory without launching
  # add --set section.key=value (repeatable) to override a value on purpose
"""
import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def fmt(v):
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt(x) for x in v) + "]"
    return str(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", help="source run directory containing flags.json")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--jax_frac", type=float, default=0.45)
    p.add_argument("--set", action="append", default=[], metavar="section.key=value")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    flags = json.load(open(os.path.join(run_dir, "flags.json")))
    flags["experiment"]["seed"] = args.seed

    overrides = {f"{sec}.{k}": v for sec, d in flags.items() if isinstance(d, dict) for k, v in d.items()}
    for s in args.set:
        k, v = s.split("=", 1)
        if k not in overrides:
            sys.exit(f"--set {k}: unknown key (not in the source run's flags.json)")
        overrides[k] = v  # parsed by main.py's _parse_value

    # flash_optimizer changed meaning on 2026-11-14: it used to apply only to critic_type=flash, and now
    # applies to any critic. Older MLP-critic runs recorded flash_optimizer=True (a script default) that
    # was ignored at the time, so replaying it verbatim would silently switch their critic optimizer.
    explicit = {s.split("=", 1)[0] for s in args.set}
    if (str(overrides.get("agent.critic_type", "mlp")) != "flash" and overrides.get("agent.flash_optimizer") is True
            and "agent.flash_optimizer" not in explicit):
        sys.exit("source run has an MLP critic with flash_optimizer=True; older runs ignored this flag "
                 "(they trained with AdamW). Pass --set agent.flash_optimizer=false to replay that run, "
                 "or --set agent.flash_optimizer=true if you really want the FlashSAC optimizer.")

    # run_name and restore_actor_path may have been changed with --set; use the effective values.
    target = os.path.join(os.path.dirname(run_dir), f"{overrides['experiment.run_name']}seed{args.seed}")
    if os.path.exists(target):
        sys.exit(f"target run directory already exists, refusing to mix logs: {target}")
    ckpt = overrides.get("checkpoint.restore_actor_path")
    ckpt = None if ckpt in (None, "None", "null") else ckpt
    if ckpt and not os.path.exists(os.path.join(REPO, ckpt)):
        sys.exit(f"restore_actor_path does not exist: {ckpt}")

    cmd = [os.path.join(REPO, ".venv", "bin", "python"), "ogpo/main.py", "--algo=ogpo"]
    cmd += [f"--{k}={fmt(v) if not isinstance(v, str) else v}" for k, v in overrides.items()]

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.device)
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.jax_frac)
    env["PYTHONPATH"] = REPO + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # robomimic imports a CLIP text model at import time; load it from the local cache only, so a
    # slow or flaky network (e.g. atlas on Wi-Fi) can't stall startup on a Hugging Face download.
    env.setdefault("HF_HUB_OFFLINE", "1")

    print(f"source: {run_dir}\ntarget: {target}\nseed={args.seed} device={args.device} "
          f"restore_actor_path={ckpt}\noverrides: {len(overrides)} keys; --set: {args.set}", flush=True)
    if args.dry:
        print(" ".join(cmd))
        return
    os.chdir(REPO)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
