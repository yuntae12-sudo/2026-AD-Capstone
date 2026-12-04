# Handoff Guide

2026-12-05: 기존 ITS 4행동 PPO/Frenet/MPC 개발과 현재 경로 지원을 종료했다.
현재 작업은 5행동 PPO·SAC·PD이며 [최신 실행 안내](onboarding/ppo-best021-handoff.md)를 따른다.
아래 ITS 설치·학습 명령은 과거 기록이다. 복원은
`python -m scripts catalog history its-retirement-20261205`와
[퇴역 기록](records/its-retirement-20261205.md)을 참고한다.

## 2026-12-04 실제 PPO 추론 통합

5행동 PPO 정식 구현은 `autonav.decision.ppo.{networks,policy}`, 연결은
`autonav.integration.ppo_sac`, 결합 평가 조율은 `autonav.evaluation.ppo_sac`다.
`python -m scripts ppo-check`와 `python -m scripts ppo-sac prepare/run`으로 실행한다.
[현재 실행 안내·모델 위치·검증 한계](onboarding/ppo-best021-handoff.md)를 먼저 읽는다.
원본 SAC의 엄격 학습 재개와 별개로 `experiments/sac-inference-migration.json`에
명시한 가중치/구현만 추론 이관했다. 신경망·보상·안전 기준은 유지했다.
PPO/SAC 고정 입력 CPU 추론 비교 통과는 실제 결합 주행 성능 합격을 뜻하지 않는다.
아래의 “팀원 PPO 미통합”은 해당 날짜의 과거 상태다.

## 2026-12-03 구조 변경 후 시작 방법

기존 `its-merge` 환경에서 저장소 루트 기준으로 한 번 설치합니다.

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

새 소스 import는 `autonav.*`, 주요 CLI는 `scripts/training/`, `scripts/dataset/`,
`scripts/evaluation/`, `scripts/visualization/`, `scripts/web/`에 있습니다.
루트 호환 파일은 정리했습니다. `python -m scripts` 또는 역할별 하위 경로를 사용합니다. [전체 이동표·원본 모델 복원](architecture/framework.md)을
먼저 확인하세요. 기존 체크포인트에 새 소스 해시를 덮어쓰면 안 됩니다.

Phase 2에서 PD는 `autonav.control.pd`, 차량 모델은 `autonav.control.vehicle_model`,
경로 검사는 `autonav.safety.trajectory`로 분리했습니다. SAC 추론은 `autonav.planning.sac`,
평가와 지표는 `autonav.evaluation.sac`에 있습니다. 기존 호환 export가 남아 있어도
새 코드와 계측은 실제 구현 모듈을 참조합니다. [Phase 2 검증·남은 범위](records/framework-phase2-20261203.md)를
확인한 뒤 이어 작업하세요. 팀원 PPO의 최신 구현은 아직 통합하지 않았습니다.

Phase 3부터 `python -m scripts`로 주요 명령을 찾고,
`python -m scripts catalog show preppo-20261202`로 현재 인계 설정·모델·결과 경로를 확인합니다.
`python -m scripts catalog verify --require-local`은 기록된 파일의 바이트만 검사합니다.
모델 실행 호환성/성능 검증은 별도입니다. [실험 목록](../experiments/README.md),
[실행 명령](../scripts/README.md), [Phase 3 검증과 한계](records/framework-phase3-20261203.md)를 참고하세요.
현재 인계용 config와 학습 당시 config는 selector가 다르므로 서로 바꾸어 쓰면 안 됩니다.

웹 서버는 사용자가 직접 실행합니다. 이미 실행 중인 서버는 자동 재시작하지 않습니다.
새 코드 적용 시 해당 웹 터미널에서 기존 서버를 종료한 뒤 실행합니다.

```bash
python scripts/web/serve_sac_dashboard.py
```

전체 일반 검증은 설치 후 `JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest tests/ -m "not slow" -q`,
웹 검증은 `node --test tests/web/*.cjs`입니다. GPU 학습과 `slow` 데이터 검증은 별도입니다.
아래 기존 ITS 설정·학습 설명과 과거 이슈 기록은 보존합니다.


## Contents

1. Prerequisites
2. First-Time Setup
3. WOMD Setup
4. Environment Verification
5. PPO Smoke Run
6. PPO Training
7. Resuming Training
8. Visualization
9. Weights & Biases (W&B)
10. Outputs
11. Troubleshooting
12. Remaining Research Work

## 1. Prerequisites

- Linux (verified on WSL2 Ubuntu 24.04) with an NVIDIA GPU + CUDA driver
- Conda / Miniconda
- Access to WOMD (Waymo Open Motion Dataset) v1.3.1 under the Waymo Open
  Dataset license, and Google Cloud auth (`gcloud`) to download shards

## 2. First-Time Setup

```bash
conda create -n its-merge python=3.10
conda activate its-merge
pip install -r requirements.txt
```

Verify JAX sees the GPU:

```bash
python -c "import jax; print(jax.devices())"
# expect: [CudaDevice(id=0)]
```

## 3. WOMD Setup

The final MERGE Dataset's runtime loader needs only the raw WOMD shards
referenced by `configs/dataset.yaml` (TRAIN) and
`configs/dataset_validation.yaml` (VALIDATION) — the canonical
`data/manifests/` artifacts (tracked in git) already encode which
maneuvers/candidates exist; only the underlying physical scene data must
be downloaded locally.

```bash
mkdir -p data/womd/training data/womd/validation

# TRAIN shards (10): training_tfexample.tfrecord-00000-of-01000 .. -00009-of-01000
gcloud storage cp \
  gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/training/training_tfexample.tfrecord-0000{0..9}-of-01000 \
  data/womd/training/

# VALIDATION shards (6): validation_tfexample.tfrecord-00000-of-00150 .. -00005-of-00150
gcloud storage cp \
  gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/validation/validation_tfexample.tfrecord-0000{0..5}-of-00150 \
  data/womd/validation/
```

Raw WOMD shards are git-ignored (`data/*`) and must never be committed.

### 20-second WOMD preparation (separate from the frozen merge runtime)

Store new large scenario datasets and derived artifacts on Storage (E:),
mounted as `/mnt/e`. Keep source code and the Conda environment in Ubuntu.
The downloaded v1.3.1 source is
`/mnt/e/Datasets/WOMD/v_1_3_1/scenario/training_20s` (1000 shards).
Do not point the existing 91-frame `tf.Example` training config at these
Scenario-protobuf files. The following standalone commands prepare and inspect
the new data without modifying that runtime:

```bash
conda activate its-merge
cd /home/autonav/2026-AD-Capstone

# Full source index: TFRecord CRC, protobuf parsing and structural validation.
# Repeating the command resumes shards whose size/mtime and index version match.
python scripts/dataset/prepare_womd20.py index

# Convert the first three scenarios, keeping every source frame and object.
python scripts/dataset/prepare_womd20.py inspect

# Replay all frames and render sampled frames as GIFs (default every 5th frame).
python scripts/dataset/prepare_womd20.py replay
```

All outputs default to
`/mnt/e/Datasets/WOMD/v_1_3_1/derived/training_20s/`:

- `index/index.sqlite`: resumable per-shard index; only run one index writer.
- `index/scenarios.csv`, `index/shards.csv`, `index/summary.json`: exported
  metadata, errors and full-scan status. `full_scan_ok` requires all 1000 shards,
  no missing sources, no failed shards/records, and no duplicate scenario IDs.
- `inspect/report.json`: unbatched Waymax conversion reports.
- `replay/report.json`: numeric replay checks. Each scene also has
  `replay_frames.csv`, `replay.gif`, and `last_frame.png` in its own subdirectory.

Use `index --limit-shards 1` for a pilot; a pilot's `full_scan_ok: false` is
expected. Use `inspect --shard-index 1 --record-indices 0 1 2` (or the same flags
with `replay`) for other scenes. `replay --render-stride 2` produces smoother
GIFs; `--no-gif` runs numeric checks only. Every source frame is checked
regardless of rendering stride. `--root` and `--output` override defaults.
The CLI defaults JAX to CPU and disables TensorFlow GPU use for these tasks.

The adapter uses the source's actual timestamps (rebased to relative int32
microseconds), tracks, validity, dimensions, map vertices and per-lane signal
states. It neither pads trajectories nor limits scenes to 64/128 objects.
The original proto retains map topology. Driveways have geometry but use
Waymax's UNKNOWN map type; SDC paths/routes are not loaded/reconstructed.
Replay uses `update_state_by_log`, checks the final trajectory against the log,
and checks signal state alignment and termination at the actual last frame.
This verifies data loading and playback, not learned control, PD tracking,
reactive traffic, fixed-shape training batches or train/validation split safety.
Future logs remain simulator data, not a policy observation specification.

Targeted verification:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q tests/scenarios/test_womd20.py
```

## 4. Environment Verification

For the new fixed-provider 20-second control loop (separate from the existing
PPO training commands), see [the WOMD control guide](architecture/womd-control.md).

```bash
PYTHONPATH=. pytest tests/ -m "not slow"
```

This runs the full targeted regression suite (fast representative-sample
tests + real-environment checks), excluding the exhaustive
`@pytest.mark.slow` full-dataset (1485 real Waymax reset) tests. Never
run plain `pytest` with no marker filter as the default verification
command.

To run the exhaustive slow suite manually (only when doing a full
manual/clean-clone verification):

```bash
PYTHONPATH=. pytest tests/ -m slow
```

## 5. PPO Smoke Run

Verifies the full Dataset -> 14D Observation -> Reward -> PPO -> Checkpoint
pipeline end-to-end on a tiny slice of TRAIN, without performing any real
training:

```bash
PYTHONPATH=. WANDB_MODE=offline python scripts/training/smoke_ppo.py \
    --max-maneuvers 2 --num-updates 2 --max-episode-steps 30
```

Writes a checkpoint to `outputs/checkpoints/smoke_seed<seed>_<timestamp>.pkl`.

## 6. PPO Training

```bash
PYTHONPATH=. python scripts/training/train_ppo.py \
    --ppo-config configs/ppo/train.yaml \
    --max-maneuvers <N> \
    --num-updates <N> \
    --max-episode-steps <N>
```

Key flags: `--seed` (override config seed), `--maneuver-ids` (explicit
comma-separated maneuver_id list, overrides `--max-maneuvers`),
`--checkpoint-path` (default
`outputs/checkpoints/train_seed<seed>_<timestamp>.pkl`),
`--dataset-config-path` (default `configs/dataset.yaml`).

## 7. Resuming Training

```bash
PYTHONPATH=. python scripts/training/train_ppo.py \
    --ppo-config configs/ppo/train.yaml \
    --resume outputs/checkpoints/<checkpoint>.pkl \
    --num-updates <N>
```

`--resume` continues `global_env_step`/`ppo_update_step` from the
checkpoint rather than restarting from zero. The checkpoint's recorded
`dataset_schema_version` must be `MERGE_DATASET_SCHEMA` ("merge_decision");
checkpoints produced before this repository's cleanup are not expected to
satisfy this and are not supported for resume.

## 8. Visualization

```bash
PYTHONPATH=. python scripts/visualization/visualize_ppo.py \
    --checkpoint outputs/checkpoints/<checkpoint>.pkl \
    --scope checkpoint
```

`--scope` accepts `checkpoint` (maneuvers the checkpoint was
trained/evaluated on) or `explicit` (with `--maneuver-ids`). Use
`--scan-only` for a fast outcome-only pass (writes `outcome_index.csv`,
`selected_episodes.json`, `manifest.json`, no rendering) or `--render-all`
to render every scanned episode. Output goes to
`outputs/visualizations/<run-id>/` (defaults to the checkpoint filename
stem).

## 9. Weights & Biases (W&B)

Set `WANDB_MODE=offline` to disable network calls (used for smoke runs
and CI), or `WANDB_MODE=online` (default in `configs/ppo/train.yaml`) to
log to a real project (`wandb_project` in the PPO config). Do not commit
any W&B API key — authenticate locally via `wandb login` or the
`WANDB_API_KEY` environment variable; never record credentials in this
repository or in any config file.

`wandb/` local run directories are git-ignored.

## 10. Outputs

`outputs/` stores run artifacts, including inputs reused by later evaluation or resume:

```
outputs/
├── checkpoints/       # scripts/training/train_ppo.py, scripts/training/smoke_ppo.py
├── visualizations/    # scripts/visualization/visualize_ppo.py
└── metrics/
```

Its local contents are Git-ignored. Checkpoints, selected-scene manifests,
archived source trees and locator progress can be inputs to later commands.
Keep them with the corresponding run metadata and hashes; do not treat the
directory as disposable cache. Raw/shared dataset indexes belong in `data/`,
while run-bound copies stay with their original experiment.

## 11. Troubleshooting

- **`ModuleNotFoundError: No module named 'src'` or `'autonav'`** — in the
  active environment, run `python -m pip install -e . --no-deps --no-build-isolation`
  from the repository root. Current entrypoints use the installed packages;
  `PYTHONPATH=.` is not required for ordinary imports. Historical checkouts
  should use the documented legacy runtime instead of mixing old and new code.
- **`FailedPreconditionError: Failed to allocate scratch buffer for
  device 0`** during tests — usually a leftover process from a previous
  run still holding the GPU. Check `ps aux | grep pytest` (or the
  relevant script) for a stale process and stop it before re-running.
- **`ValueError: Unknown shard: source_shard='validation_...' does not
  match the basename of any physical path`** — a VALIDATION-split
  maneuver was reset against a TRAIN-only `MergeEnvironment`. Waymax
  binds exactly one physical split per `DatasetExpansionConfig`; use
  `configs/dataset_validation.yaml` (a separate `MergeEnvironment`
  instance) for VALIDATION-split resets.
- **Checkpoint fails to resume with a dataset-schema error** — the
  checkpoint was produced before the final MERGE Dataset contract. Only
  checkpoints produced by the current `scripts/training/train_ppo.py`/
  `scripts/training/smoke_ppo.py` (schema `merge_decision`) are supported.

## 12. Remaining Research Work

- Full PPO training / hyperparameter tuning has not been run — only
  pipeline-verification smoke runs.
- A formal final rule-based FSM baseline (for comparison against PPO) is
  not implemented.
- On 2026-12-04, 15 additional dataset-construction scripts were moved to
  `scripts/dataset/`; the original root paths remain compatibility entrypoints.
  Use [the file map](architecture/framework-file-moves-20261204.json) for the
  current locations. Moving the files does not mean the entire dataset
  construction chain was re-executed or its research criteria revalidated.
