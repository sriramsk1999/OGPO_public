"""Fault-injection test: a run must survive MuJoCo FatalErrors in eval workers and in the training env.

Runs a short ToolHang job in-process with RobomimicLowdimWrapper.step patched to raise mujoco.FatalError:
  - in every eval worker on its INJECT_EVAL_AT-th step, during the first evaluation only (marker file),
  - in the training env on its INJECT_TRAIN_AT-th step, once (marker file).
Expected log lines: "[eval] simulator error ..." and "[train] simulator error ...", then "TEST PASSED".

Usage (from the repo root, needs a GPU):
  CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled .venv/bin/python scripts/ogpo/test_sim_error_recovery.py
"""
import json
import os
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)

import mujoco

import envs.robomimic_utils as ru

MARK = tempfile.mkdtemp(prefix="simerr_")
EVAL_MARK, TRAIN_MARK = os.path.join(MARK, "eval_done"), os.path.join(MARK, "train_done")
INJECT_EVAL_AT, INJECT_TRAIN_AT = 50, 1500
MAIN_PID = os.getpid()
_orig_step = ru.RobomimicLowdimWrapper.step
_count = {"n": 0}


def _patched_step(self, action):
    _count["n"] += 1
    if os.getpid() != MAIN_PID:  # eval worker (forked)
        if _count["n"] == INJECT_EVAL_AT and not os.path.exists(EVAL_MARK):
            open(EVAL_MARK + f".{os.getpid()}", "w").close()
            raise mujoco.FatalError("injected eval error (test)")
    elif _count["n"] == INJECT_TRAIN_AT and not os.path.exists(TRAIN_MARK):
        open(TRAIN_MARK, "w").close()
        raise mujoco.FatalError("injected train error (test)")
    return _orig_step(self, action)


ru.RobomimicLowdimWrapper.step = _patched_step

flags = json.load(open("exp/ogpo/OGPO/toolhang/tool_hang-ph-low_dim/th_sb_onlyseed1/flags.json"))
over = {f"{s}.{k}": v for s, d in flags.items() if isinstance(d, dict) for k, v in d.items()}
over.update({
    "experiment.run_name": "smk_simerr", "experiment.wandb_name": "smk_simerr", "experiment.log": False,
    "experiment.seed": 123, "training.online_steps": 3000, "buffer.start_training": 1000,
    "intervals.eval_interval": 1000, "intervals.log_interval": 500, "intervals.save_interval": 10**7,
    "eval.n_eval_envs": 4, "eval.eval_episodes": 1,
})


def fmt(v):
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt(x) for x in v) + "]"
    return str(v)


sys.argv = ["ogpo/main.py", "--algo=ogpo"] + [f"--{k}={fmt(v)}" for k, v in over.items()]


# After the first eval has hit its injected errors, mark it so the rebuilt workers run clean.
from ogpo.utils import main_helper as mh  # noqa: E402

_rb = mh.RebuildableVectorEnv.rebuild


def _rebuild_and_mark(self):
    open(EVAL_MARK, "w").close()
    return _rb(self)


mh.RebuildableVectorEnv.rebuild = _rebuild_and_mark

from ogpo import main as ogpo_main  # noqa: E402

ogpo_main.main()
assert os.path.exists(EVAL_MARK), "eval error was never injected/handled"
assert os.path.exists(TRAIN_MARK), "train error was never injected/handled"
print("TEST PASSED", flush=True)
