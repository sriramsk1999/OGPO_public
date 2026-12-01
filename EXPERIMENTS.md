# Reproducing the FlashSAC-critic OGPO experiments

This file gives the command for every run used in `final_analysis/`, whose run registry is `final_analysis/runs.py`. It covers 2 BC runs, 11 configs × 3 seeds, and 7 single-seed supporting runs.

Every command was checked against the run's saved `flags.json`. Each command was expanded in bash and in zsh, then passed through `ogpo/main.py`'s config loader at the head of branch `flash_ogpo` (`4f57012`). The result matched the recorded config key for key, apart from three recording artifacts that do not change what ran (see [Consistency checks](#5-provenance-and-consistency-checks)). The commands reproduce the configuration. They do not promise bit-identical curves.

## 1. Setup

Run these on branch `flash_ogpo`, from the repo root:

```sh
uv sync --extra cuda12 --extra robomimic      # atlas used --extra cuda13
```

- **Datasets** (robomimic v1.5 low-dim): `~/.robomimic/tool_hang/ph/low_dim_v15.hdf5` and `~/.robomimic/transport/mh/low_dim_v15.hdf5`. To keep them elsewhere, set `ROBOMIMIC_DATASET_ROOT`.
- **CLIP:** importing robomimic loads CLIP ViT-L/14 (`robomimic/utils/lang_utils.py`). The model goes to `~/tmp/clip` and the tokenizer to `~/.cache/huggingface/hub`. Let the first import download them once. After that, set `HF_HUB_OFFLINE=1` so that startup never waits on Hugging Face.
- **W&B:** runs log to the W&B project `OGPO`. Export `WANDB_API_KEY` in your own shell and never write it into a file, or set `WANDB_MODE=offline` instead. Leave `experiment.log=true` (the default), because `flags.json` and the CSVs are only written when it is on.

Set these in every shell that launches runs:

```bash
export PYTHONPATH=$PWD
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
export CUDA_VISIBLE_DEVICES=0
```

These are the values that `scripts/ogpo/*.sh` and `scripts/ogpo/rerun_seed.py` set:
- Only the shell scripts set `MUJOCO_GL=egl`. Low-dim robomimic envs are built with rendering off.
- Only `rerun_seed.py` sets `HF_HUB_OFFLINE=1`.
- A memory fraction of 0.45 lets two runs share a 24 GB GPU. `tr_bc` used 0.3.
- Pick the GPU for each run with `CUDA_VISIBLE_DEVICES`.

**How to launch.** Each `uv run python ogpo/main.py ...` line below is one run of 2M env steps. A run takes about 25 h alone on an RTX 4090, or about 40 h with two runs sharing the GPU.
1. Define the task's arrays first: `TH_BASE`/`TH_RL` or `TR_BASE`/`TR_RL`.
2. Define the config's `CFG` array.
3. Launch each line detached, with a fresh log name each time, because zsh has `noclobber` set. On atlas, which drops ssh, use `setsid nohup`:

```sh
nohup uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1 > th_ogpo_ca_s1.out 2>&1 &
```

Output lands in `exp/ogpo/OGPO/<run_group>/<env>/<run_name>seed<seed>/`, which holds `flags.json`, `eval_sde.csv`, `eval.csv`, `online_agent.csv`, and `params_*.pkl` every 500k steps.

Any value not on a command line comes from `ogpo/configs/algos/ogpo.yaml` on top of `common.yaml`. The defaults that the configs below vary are:
- `num_qs=10`, `q_agg=mean`, `tau=0.05`, `batch_size=256`
- `adv_strategy=vanilla`, `success_buffer.use_success_buffer=true`, `use_bc_regularization=true`, `use_success_buffer_q=false`
- `critic_type=mlp`, `flash_optimizer=null` (null means the FlashSAC optimizer is on only for `critic_type=flash`)
- `flash_g_max=5`

The MLP critic's online optimizer is AdamW at `ppo_lr=4.5e-5`. The FlashSAC optimizer is Adam with a cosine decay from 3e-4 to 1.5e-4 over 2M steps.

## 2. Gotchas that change results

1. **zsh does not word-split `$VAR`.**
   - In zsh, `ARGS="--a=1 --b=2"; bash scripts/ogpo/toolhang_flash.sh $ARGS` passes a single argument. The script applies the first flag. The rest reach `main.py` as top-level keys without the `agent.` prefix, and nothing reads them.
   - This is why `th_flash_sbseed1` and `th_flash_caseed1` were meant to run with `q_agg=mean, flash_g_max=10` but actually ran with `min` and `5`. Their `flags.json` files carry stray top-level `q_agg`/`flash_g_max` keys.
   - The commands here avoid the problem: they use arrays (`"${ARR[@]}"` splits the same way in bash and zsh) and inline values. They also quote any argument containing `[...]`, because zsh's `NOMATCH` option turns those into errors.
2. **Stale `flash_optimizer`.**
   - Since 2026-11-14, `agent.flash_optimizer` applies to any critic. Before that, it applied only to the FlashSAC critic.
   - So MLP runs from before that date that record `true` (`th_sb_onlyseed1`, `th_ca_onlyseed1`) actually trained with AdamW. Replaying `true` now silently switches them to the FlashSAC optimizer. That is how the excluded `th_sb_only_flashoptseed2` happened.
   - The commands pass `--agent.flash_optimizer=false` for these configs.
   - `th_mlp_flashopt_sb` is the one MLP run meant to use the FlashSAC optimizer. It ran after the change.
   - `rerun_seed.py` refuses to replay a stale `true` unless you pass `--set agent.flash_optimizer=...`.
3. **Transport uses `use_success_buffer_q=false` in every arm.** `scripts/ogpo/transport.sh` defaults to `true` (the paper's Transport setting), and `tr_bc` recorded `true` (BC only trains the actor, so it had no effect there). The FlashSAC critic does not support this option, so all Transport online runs turn it off, including the OGPO arms. `TR_RL` sets it explicitly.
4. **The BC checkpoint step depends on the data.**
   - BC stops at the first eval where SDE success is at least 0.45 (`bc.clip_bc=true`, `clip_bc_threshold=0.45`, `clip_bc_wrt=SDE`) and saves `params_<step>.pkl` there.
   - That was step 200k for ToolHang, with evals every 10k, and step 740k for Transport, with evals every 20k.
   - A rerun may stop at a different step. Point `TH_BC_CKPT`/`TR_BC_CKPT` at the file your run wrote. To reuse the original checkpoints, copy them from MAGI. `exp/` is gitignored.

## 3. ToolHang (`tool_hang-ph-low_dim`)

`TH_BASE` holds the `scripts/ogpo/toolhang.sh` values that differ from the yaml defaults. Some of them are inert here:
- `tf_*` (the backbones are MLPs)
- `chi_po_R_max` (`chi_po` is off)
- `awr_beta` (no AWR)

They are kept so that the config equals `flags.json`.

```bash
TH_BASE=(--algo=ogpo --experiment.project=OGPO --experiment.run_group=toolhang
  --experiment.save_dir=exp/ogpo --env.name=tool_hang-ph-low_dim --buffer.start_training=40000
  --buffer.utd_pi=1 --buffer.utd_q=1 --intervals.eval_interval_bc=10000 --bc.clip_bc_wrt=SDE
  --dataset.p_aug=0.0 '--agent.actor_hidden_dims=[512,512,512,512,512]' --agent.actor_tau=0.005
  --agent.awr_beta=10 --agent.bc_coeff=1.0 --agent.chi_po_R_max=100.0
  --agent.constant_noise_std=0.05 --agent.discount=0.999 --agent.error_correct_ode_to_sde=false
  --agent.horizon_length=8 --agent.max_noise_std=0.01 --agent.min_noise_std=0.01
  --agent.tf_pi_embed_dim=256 --agent.tf_pi_heads=4 --agent.tf_pi_layers=8
  --agent.tf_q_embed_dim=256 --agent.tf_q_heads=4 --agent.tf_q_layers=8
  --agent.use_constant_noise=false --agent.use_denoiser=false --agent.use_tapered_noise=true
  '--agent.value_hidden_dims=[512,512,512,512,512]')
TH_BC_CKPT=exp/ogpo/OGPO/toolhang/tool_hang-ph-low_dim/th_bcseed1/params_200000.pkl
TH_RL=("${TH_BASE[@]}" --training.bc_pi_steps=0 --training.online_steps=2000000
  "--checkpoint.restore_actor_path=$TH_BC_CKPT")
```

### BC pretraining: `th_bc` → `th_bcseed1/params_200000.pkl`

This run reached about 0.55 SDE success.

```bash
uv run python ogpo/main.py "${TH_BASE[@]}" --experiment.run_name=th_bc --experiment.wandb_name=th_bc \
  --training.bc_pi_steps=500000 --training.online_steps=0 --agent.adv_strategy=conservative --experiment.seed=1
```

`adv_strategy` has no effect in BC. It is there to match `flags.json`. The run was originally launched as `bash scripts/ogpo/toolhang.sh --seed=1 --device=0 --online_steps=0 --run_name=th_bc --wandb_name=th_bc` (`outs/notes.md`), which gives the same config at HEAD.

### OGPO, none: `th_ogpo_vanilla`

MLP critic with no SB, no CA, and BC regularization off. With SB off, BC regularization would otherwise fall back to replay data.

```bash
CFG=(--experiment.run_name=th_ogpo_vanilla --experiment.wandb_name=th_ogpo_vanilla
  --success_buffer.use_success_buffer=false --agent.use_bc_regularization=false)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### OGPO+ (SB): `th_sb_only`

MLP critic with SB. The run used AdamW (see gotcha 2).

```bash
CFG=(--experiment.run_name=th_sb_only --experiment.wandb_name=th_sb_only
  --agent.flash_optimizer=false)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### OGPO+CA (SB+CA): `th_ogpo_ca`

MLP critic with SB and CA.

```bash
CFG=(--experiment.run_name=th_ogpo_ca --experiment.wandb_name=th_ogpo_ca
  --agent.adv_strategy=conservative)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### FlashSAC, none: `th_flash_none`

FlashSAC critic with 10 critics, a min target and bound 5, trained with the FlashSAC optimizer, τ 0.01 and batch 512. No SB, no CA, and no BC regularization.

```bash
CFG=(--experiment.run_name=th_flash_none --experiment.wandb_name=th_flash_none
  --agent.critic_type=flash --agent.flash_optimizer=true --agent.q_agg=min --agent.tau=0.01
  --agent.batch_size=512 --success_buffer.use_success_buffer=false --agent.use_bc_regularization=false)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### FlashSAC + SB: `th_flash_sb`

```bash
CFG=(--experiment.run_name=th_flash_sb --experiment.wandb_name=th_flash_sb
  --agent.critic_type=flash --agent.flash_optimizer=true --agent.q_agg=min --agent.tau=0.01
  --agent.batch_size=512)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### FlashSAC + SB + CA: `th_flash_ca_sb`

```bash
CFG=(--experiment.run_name=th_flash_ca_sb --experiment.wandb_name=th_flash_ca_sb
  --agent.critic_type=flash --agent.flash_optimizer=true --agent.q_agg=min --agent.tau=0.01
  --agent.batch_size=512 --agent.adv_strategy=conservative)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### FlashSAC critic, OGPO opt, SB: `th_flash_ogpoopt_sb`

FlashSAC critic (min target, bound 5) trained with OGPO's settings: AdamW at 4.5e-5, τ 0.05 and batch 256.

```bash
CFG=(--experiment.run_name=th_flash_ogpoopt_sb --experiment.wandb_name=th_flash_ogpoopt_sb
  --agent.critic_type=flash --agent.flash_optimizer=false --agent.q_agg=min)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### Single-seed supporting runs (ToolHang)

```bash
CFG=(--experiment.run_name=th_ca_only --experiment.wandb_name=th_ca_only
  --success_buffer.use_success_buffer=false --agent.use_bc_regularization=false
  --agent.adv_strategy=conservative --agent.flash_optimizer=false)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1

CFG=(--experiment.run_name=th_flash_ca --experiment.wandb_name=th_flash_ca
  --agent.critic_type=flash --agent.flash_optimizer=true --agent.q_agg=min --agent.tau=0.01
  --agent.batch_size=512 --success_buffer.use_success_buffer=false --agent.use_bc_regularization=false
  --agent.adv_strategy=conservative)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1

CFG=(--experiment.run_name=th_mlp_flashopt_sb --experiment.wandb_name=th_mlp_flashopt_sb
  --agent.flash_optimizer=true --agent.tau=0.01 --agent.batch_size=512)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1

CFG=(--experiment.run_name=th_mlp_min_sb --experiment.wandb_name=th_mlp_min_sb
  --agent.flash_optimizer=false --agent.q_agg=min)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1

CFG=(--experiment.run_name=th_flash_mean_sb --experiment.wandb_name=th_flash_mean_sb
  --agent.critic_type=flash --agent.flash_optimizer=true --agent.tau=0.01 --agent.batch_size=512)
uv run python ogpo/main.py "${TH_RL[@]}" "${CFG[@]}" --experiment.seed=1
```

The runs above, in order:
- "TH OGPO, CA only" (`th_ca_onlyseed1`). Its `flags.json` says `flash_optimizer=true`, which is stale (gotcha 2); the run trained with AdamW.
- "TH FlashSAC, CA only" (`th_flash_caseed1`). It was meant to use a mean target with bound 10, but it ran with min and bound 5 (gotcha 1). The command reproduces what actually ran.
- "TH OGPO critic, Flash opt, SB" (`th_mlp_flashopt_sbseed1`).
- "TH OGPO critic, min target, SB" (`th_mlp_min_sbseed1`).
- "TH FlashSAC, mean target, SB" (`th_flash_mean_sbseed1`).

## 4. Transport (`transport-mh-low_dim`)

`TR_BASE` holds the `scripts/ogpo/transport.sh` values that differ from the yaml defaults.

```bash
TR_BASE=(--algo=ogpo --experiment.project=OGPO --experiment.run_group=transport
  --experiment.save_dir=exp/ogpo --env.name=transport-mh-low_dim --buffer.start_training=40000
  --buffer.utd_pi=1 --buffer.utd_q=1 --intervals.eval_interval_bc=20000 --bc.clip_bc_wrt=SDE
  --dataset.p_aug=0.0 '--agent.actor_hidden_dims=[512,512,512,512,512]' --agent.actor_tau=0.005
  --agent.awr_beta=10 --agent.bc_coeff=1.0 --agent.chi_po_R_max=100.0
  --agent.chi_po_ensemble_alpha=1.0 --agent.constant_noise_std=0.05 --agent.discount=0.999
  --agent.error_correct_ode_to_sde=false --agent.horizon_length=8 --agent.max_noise_std=0.01
  --agent.min_noise_std=0.01 --agent.tf_pi_embed_dim=256 --agent.tf_pi_heads=4
  --agent.tf_pi_layers=8 --agent.tf_q_embed_dim=256 --agent.tf_q_heads=4 --agent.tf_q_layers=8
  --agent.use_constant_noise=false --agent.use_constant_scheduler_for_bc=false
  --agent.use_denoiser=false --agent.use_tapered_noise=true
  '--agent.value_hidden_dims=[512,512,512,512,512]')
TR_BC_CKPT=exp/ogpo/OGPO/transport/transport-mh-low_dim/tr_bcseed1/params_740000.pkl
TR_RL=("${TR_BASE[@]}" --training.bc_pi_steps=0 --training.online_steps=2000000
  --agent.use_success_buffer_q=false "--checkpoint.restore_actor_path=$TR_BC_CKPT")
```

### BC pretraining: `tr_bc` → `tr_bcseed1/params_740000.pkl`

This run reached about 0.47–0.52 SDE success.

```bash
uv run python ogpo/main.py "${TR_BASE[@]}" --experiment.run_name=tr_bc --experiment.wandb_name=tr_bc \
  --training.bc_pi_steps=1000000 --training.online_steps=0 --agent.adv_strategy=conservative \
  --agent.use_success_buffer_q=true --experiment.seed=1
```

`tr_bc` ran on atlas, and its exact command line is not logged in this checkout. `bash scripts/ogpo/transport.sh --seed=1 --device=0 --jax_frac=0.3 --online_steps=0 --run_name=tr_bc --wandb_name=tr_bc` gives a config identical to its `flags.json`.

### OGPO+ (SB): `tr_sb_only`

```bash
CFG=(--experiment.run_name=tr_sb_only --experiment.wandb_name=tr_sb_only)
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### OGPO+CA (SB+CA): `tr_ogpo_ca`

```bash
CFG=(--experiment.run_name=tr_ogpo_ca --experiment.wandb_name=tr_ogpo_ca
  --agent.adv_strategy=conservative)
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### FlashSAC + SB + CA: `tr_flash_ca_sb`

`flash_optimizer` is left at `null`, which turns the FlashSAC optimizer on for `critic_type=flash`.

```bash
CFG=(--experiment.run_name=tr_flash_ca_sb --experiment.wandb_name=tr_flash_ca_sb
  --agent.critic_type=flash --agent.q_agg=min --agent.tau=0.01 --agent.batch_size=512
  --agent.adv_strategy=conservative)
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### FlashSAC critic, OGPO opt, SB: `tr_flash_ogpoopt_sb`

Bound 5, min target, AdamW, τ 0.05, batch 256.

```bash
CFG=(--experiment.run_name=tr_flash_ogpoopt_sb --experiment.wandb_name=tr_flash_ogpoopt_sb
  --agent.critic_type=flash --agent.flash_optimizer=false --agent.q_agg=min)
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=1
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=2
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=3
```

### Single-seed supporting runs (Transport)

These are "TR FlashSAC + SB (bound 5)" (`tr_flash_sbseed1`) and "TR FlashSAC + SB (bound 10)" (`tr_flash_sb_g10seed1`). Both collapsed to 0 success and were stopped by hand, at 240k and 480k steps respectively. The commands are written for the full 2M steps.

```bash
CFG=(--experiment.run_name=tr_flash_sb --experiment.wandb_name=tr_flash_sb
  --agent.critic_type=flash --agent.q_agg=min --agent.tau=0.01 --agent.batch_size=512)
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=1

CFG=(--experiment.run_name=tr_flash_sb_g10 --experiment.wandb_name=tr_flash_sb_g10
  --agent.critic_type=flash --agent.q_agg=min --agent.tau=0.01 --agent.batch_size=512
  --agent.flash_g_max=10)
uv run python ogpo/main.py "${TR_RL[@]}" "${CFG[@]}" --experiment.seed=1
```

## 5. Provenance and consistency checks

**How the original runs were launched.**
- **ToolHang seed 1:** `scripts/ogpo/toolhang.sh` for `th_bc` and the MLP-critic configs, and `scripts/ogpo/toolhang_flash.sh` for the FlashSAC configs and the MLP controls `th_mlp_flashopt_sb` and `th_mlp_min_sb`. Both scripts were given inline overrides, and the logs are in `outs/`.
- **Every seed 2–3 run, and every Transport online run:** `scripts/ogpo/rerun_seed.py`, which replays a source run's `flags.json` key by key.
  - Transport seed-1 runs replayed `tr_bcseed1` with `--set` overrides (repo-root `tr_*.out`).
  - `tr_flash_ca_sbseed1..3` ran on atlas. Their `flags.json` equals `tr_flash_sbseed1`'s plus `adv_strategy=conservative`.
- **If you have the run directories:** you can replay exactly with `rerun_seed.py <seed-1 run dir> --seed N --device D` (for `th_sb_only`, add `--set agent.flash_optimizer=false`).
  - `--dry` prints the full command of about 270 flags.
  - The check that the target already exists runs before `--dry`, so `--dry` refuses for seeds that already exist. Add `--set experiment.run_name=<new>` to inspect one.

**Seed consistency.** I compared all `flags.json` files in each config against seed 1. They differ only in `experiment.seed`, apart from the recording artifacts below. None of these changed what ran:
- `th_ogpo_vanillaseed1`, `th_ogpo_caseed1` and `th_bcseed1` have no `critic_type`/`flash_*` keys, because they ran before the FlashSAC port existed. Seeds 2–3 record the defaults (`critic_type=mlp`, `flash_optimizer=null`).
- `th_sb_onlyseed1` records `flash_optimizer=true`. This is stale, and the run trained with AdamW. Seeds 2–3 record `false`.
- `th_flash_sbseed1` (and the single-seed `th_flash_caseed1`) has stray top-level `q_agg=mean` and `flash_g_max=10` keys, from gotcha 1. `rerun_seed.py` replays only the config sections, so seeds 2–3 lack these keys. All three seeds ran with `agent.q_agg=min` and `agent.flash_g_max=5`.

The commands above were verified against `flags.json` after normalizing these three artifacts: missing `flash_*` keys were filled with the defaults, the stale `true` was set to `false`, and the stray keys were dropped.

**Code version.** The commands target `4f57012`, but many runs predate it:
- The seed-1 ToolHang runs and `th_bc` (Oct 31 – Nov 17) ran on earlier, partly uncommitted states of this branch. The FlashSAC code was committed in `4649579` (Nov 17).
- MuJoCo-error recovery arrived in `35ba513` (Nov 23). Runs before that would die on a MuJoCo `FatalError` instead of recovering.

The configs match, but I could not check whether the FlashSAC critic code changed between the Nov 3–17 seed-1 runs and `4649579`.

**Not covered.** These runs are excluded from the results:
- `th_sb_only_flashoptseed2`: OGPO+ seed 2 that used the FlashSAC optimizer by mistake.
- `th_flash_ca_sbseed2_crashed1580k`: hit a MuJoCo crash. Its config is identical to `th_flash_ca_sbseed2`.
- `tr_ogpo_caseed2_aborted209k` and `tr_sb_onlyseed2_aborted209k`: stopped to free a GPU. Their configs are identical to the seed-2 reruns.

The older pilots `th_flash`, `th_vanilla_min2`, `th_flash_qw` and `th_vanilla_qw` are not in `runs.py` and are not covered here.
