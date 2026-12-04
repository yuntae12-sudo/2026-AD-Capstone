# 2026-AD-Capstone

현재 개발 대상은 **PPO → SAC → Seven-Fan → PD → Waymax**입니다.
팀원의 5행동 PPO 추론을 통합했으며 `python -m scripts ppo-sac`로 SAC와 결합 평가합니다.
통합 실행 확인과 주행 성능 합격은 별개이며 현재 모델은 개발 평가 후보입니다.

2026-12-03 Phase 1에서 구현 내용은 유지하고 소스를 `src/autonav/`로 옮겼습니다.
Phase 2에서는 PD·차량 모델·경로 검사와 SAC 학습·추론·평가를 역할별로 분리했습니다.
`src.*` 자료형 호환과 과거 소스 복원은 유지하며, 실행은 정식 경로를 사용합니다.
Phase 3에서는 `experiments/`에 설정·모델·결과 연결 목록을 만들고,
`python -m scripts`로 주요 실행 명령을 찾도록 정리했습니다.
2026-12-05 기존 ITS의 **4행동 PPO → Frenet → LTV-MPC** 개발을 종료하고 전용
코드·설정을 현재 경로에서 제거했습니다. 당시 소스는 Git과
`python -m scripts catalog history its-retirement-20261205`로 복원합니다. 모델·결과는 보존합니다.

기존 Conda 환경을 활성화한 뒤 저장소 루트에서 설치합니다. 수치 라이브러리는
기존 requirements와 설치 환경을 유지합니다.

```bash
conda activate its-merge
python -m pip install -e . --no-deps --no-build-isolation
python -m scripts
python -m scripts catalog list
python scripts/training/train_sac_five_behavior.py --help
python -m scripts ppo-sac --help
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest tests/ -m 'not slow' -q
node --test tests/web/*.cjs
```

- [현재 구조·이동표·실행 호환성](docs/architecture/framework.md)
- [인계 가이드](docs/HANDOFF.md) · [협업 규약](docs/onboarding/collaboration.md)
- [Phase 1 작업·검증 기록](docs/records/framework-phase1-20261203.md)
- [Phase 2 책임 분리·검증 기록](docs/records/framework-phase2-20261203.md)
- [현재 인계 후보·과거 실험 연결](experiments/README.md) · [공통 실행 명령](scripts/README.md)
- [Phase 3 검증 기록](docs/records/framework-phase3-20261203.md) · [파일 정리·삭제 판단](docs/records/framework-cleanup-20261203.md)

과거 체크포인트는 소스 경로와 내용까지 검사합니다. 새 패키지에서 바로 재개하면
검증에 실패할 수 있습니다. **해시 검사를 유지한 원본 소스 복원 명령**은
[호환 실행 안내](docs/architecture/framework.md#과거-체크포인트와-실행)를 따릅니다.
현재 설정은 `configs/`, 데이터는 `data/`, 모델·결과는 `outputs/`에 둡니다.
삭제된 ITS 전용 설정은 위 복원 기록에서 찾습니다.

---

아래는 기존 ITS 연구 설명입니다. 당시 결과·명령 기록을 보존하며,
현재 Capstone 5행동 구현과 혼동하지 않도록 구분합니다. 아래 ITS 명령·폴더는
현재 checkout에서 실행하는 안내가 아닙니다. 현재 자료형에 필요한 `src.*` 호환은 유지하며,
퇴역한 ITS import와 실행 명령은 복원된 당시 소스에서만 사용합니다.

## 기존 ITS-Merge-Decision 연구

Research title:

- Korean: Waymax 기반 자율주행 합류 상황에서 PPO 기반 행동 의사결정 연구
- English: PPO-Based Behavior Decision-Making for Autonomous Vehicle Merging in Waymax

## 1. Overview

This repository implements a PPO-based high-level behavior decision policy
(KEEP / FOLLOW / MERGE / STOP) for autonomous-vehicle lane-merge scenarios,
built on real WOMD (Waymo Open Motion Dataset) logged scenes and the Waymax
simulator. Behavior decisions are executed by a common downstream
Frenet-frame planner and an LTV-MPC tracking controller, so the PPO policy
only ever needs to reason over a compact discrete action space, not raw
acceleration/steering.

## 2. Architecture

```
WOMD (raw logged scenes)
    ↓
MERGE Dataset construction (scene/maneuver detection, tiering, splitting)
    ↓
Final MERGE Dataset (frozen: data/manifests/)
    ↓
14D Observation (src/environment/observation_builder.py)
    ↓
PPO policy: KEEP / FOLLOW / MERGE / STOP  (src/policies/ppo/)
    ↓
Reward: Terminal + Safety + Progress + Decision  (src/rewards/)
    ↓
Frenet Planner -> LTV-MPC  (src/planning/, src/control/)
    ↓
Waymax simulation step
    ↓
Checkpoint / W&B / Visualization
```

## 3. Repository Structure

```
ITS-Merge-Decision/
├── configs/
│   ├── dataset.yaml                # WOMD TRAIN shards (final PPO runtime)
│   ├── dataset_validation.yaml     # WOMD VALIDATION shards (tests/tooling only)
│   ├── merge.yaml                  # merge-scenario / lane-assignment config
│   ├── observation.yaml            # frozen 14D observation contract
│   ├── downstream.yaml             # Frenet + LTV-MPC downstream config
│   ├── reward.yaml                 # final PPO reward
│   └── ppo/
│       ├── train.yaml              # canonical training config
│       └── smoke.yaml              # pipeline-verification smoke config
├── data/
│   ├── womd/                       # raw WOMD shards (git-ignored, user-provided)
│   └── manifests/                  # final MERGE Dataset artifacts (tracked)
├── src/
│   ├── environment/                # MergeEnvironment, observation builder, dataset loading
│   ├── scenarios/                  # merge/lane-assignment/scenario feature extraction
│   ├── rewards/                    # reward computation
│   ├── policies/ppo/               # PPO networks + train state
│   ├── training/                   # trainer, config loading, rollout
│   ├── planning/                   # Frenet planner
│   ├── control/                    # LTV-MPC tracking controller
│   ├── tracking/                   # object tracking helpers
│   └── visualization/              # rendering utilities
├── scripts/
│   ├── train_ppo.py                # canonical PPO training entrypoint
│   ├── smoke_ppo.py                # canonical PPO smoke-verification entrypoint
│   ├── visualize_ppo.py            # canonical checkpoint visualization entrypoint
│   └── (dataset construction)      # minimal raw-WOMD -> frozen-dataset reproduction chain
├── tests/                          # pytest suite (see Section 7 of docs/HANDOFF.md)
├── outputs/                        # generated artifacts only (checkpoints/visualizations/metrics)
├── docs/
│   └── HANDOFF.md                  # setup, training, resume, visualization, troubleshooting
├── requirements.txt
└── README.md
```

## 4. Environment

Verified working environment:

- WSL2, Ubuntu 24.04
- Conda environment: `its-merge`, Python 3.10
- NVIDIA RTX 4060, JAX with CUDA support (`jax.devices()` -> `[CudaDevice(id=0)]`)
- Waymax (GitHub main-based install, pinned commit in `requirements.txt`)
- WOMD Motion Dataset v1.3.1
- Key dependencies: `jax`, `flax`, `optax`, `scipy`, `tensorflow`, `waymax`,
  `numpy`, `pyyaml`, `matplotlib`, `pillow`, `wandb`, `pytest`

See [docs/HANDOFF.md](docs/HANDOFF.md) for full setup instructions.

For branch, pull request, review, and validation rules, see
[CONTRIBUTING.md](CONTRIBUTING.md).

The new PPO–SAC–PD interface foundation is documented separately in
[the schema 3 planning contract](docs/contracts/planning.md).
Its initial fixed-provider control loop and smoke command are described in
[the 20-second WOMD control guide](docs/architecture/womd-control.md).

For the five-behavior best 021 delivery, see the
[PPO handoff guide](docs/onboarding/ppo-best021-handoff.md) and
[model card](docs/models/ppo-best021.md).
The canonical inference code is `autonav.decision.ppo`; use `python -m scripts ppo-check`
or `python -m scripts ppo-sac prepare/run`. SAC inference migration is explicit and
does not relax training-resume source checks. Joint driving performance is not yet evaluated.

## 5. Dataset

The final MERGE Dataset is built from real WOMD logged scenes: 10 TRAIN
shards (`training_tfexample.tfrecord-00000-of-01000` .. `-00009-of-01000`)
and 6 VALIDATION shards (`validation_tfexample.tfrecord-00000-of-00150` ..
`-00005-of-00150`). Candidate maneuvers are detected, geometrically
classified, tiered (A/B/C/INELIGIBLE), and filtered to a decision-context
eligible CORE/SUPPORT set.

Frozen final counts (never expected to change without an explicit new
freeze): **TRAIN = 1097**, **VALIDATION = 388**.

Canonical tracked artifacts (`data/manifests/`):

- `merge_maneuvers.csv`, `merge_decision_manifest.csv`, `merge_split.csv` —
  maneuver/manifest/split tables
- `evidence_training.jsonl`, `evidence_validation.jsonl` — per-candidate
  decision-context evidence, keyed by `candidate_id`
- `freeze.json` — provenance record (dataset version, git SHA, filter
  config hash, canonical manifest hash, candidate counts, known
  limitations)

The sole runtime loader is `load_decision_dataset_maneuver_specs` in
[src/environment/full_split_evaluator.py](docs/records/its-retirement-20261205.md),
which filters by Tier A/B, `dataset_role` CORE/SUPPORT, and
`merge_context_status == MERGE_CONTEXT_ELIGIBLE`, and enforces
`MERGE_DATASET_SCHEMA = "merge_decision"`.

The minimal raw-WOMD -> frozen-dataset reproduction chain is kept under
`scripts/` (construction-only scripts, e.g. `build_merge_manifest.py`,
`extract_merge_v2_evidence.py`) for provenance/reproducibility; it is not
required for training, smoke-testing, or visualization, which only ever
read the frozen `data/manifests/` artifacts above.

## 6. Quick Start

```bash
conda activate its-merge

# Verify the pipeline end-to-end with a tiny smoke run (fresh checkpoint, WANDB offline)
PYTHONPATH=. WANDB_MODE=offline python scripts/training/smoke_ppo.py \
    --max-maneuvers 2 --num-updates 2 --max-episode-steps 30

# Visualize a checkpoint's rollout outcomes
PYTHONPATH=. python scripts/visualization/visualize_ppo.py \
    --checkpoint outputs/checkpoints/<checkpoint>.pkl --scope checkpoint
```

See [docs/HANDOFF.md](docs/HANDOFF.md) for full training/resume/visualization
commands.

## 7. PPO

- Observation: 14D vector (`src/environment/observation_builder.py`),
  frozen contract in `configs/observation.yaml`.
- Action space: `KEEP / FOLLOW / MERGE / STOP`
  (`src/environment/behavior_action.py`), executed downstream through a
  shared Frenet planner + LTV-MPC (`downstream_mode: "frenet_mpc"`).
- Network: 14 -> 256 -> 64 -> 32 -> {4 logits | 1 value}, tanh activations;
  separate policy/value stacks (no shared parameters).
- Hyperparameters (`configs/ppo/train.yaml`): `learning_rate=3e-4`,
  `gamma=0.99`, `gae_lambda=0.95`, `clip_epsilon=0.2`, `value_coef=0.5`,
  `entropy_coef=0.01`, `max_grad_norm=0.5`, `ppo_epochs=4`,
  `num_minibatches=4`.
- `configs/ppo/smoke.yaml` inherits the same architecture/hyperparameters
  and only overrides run-size knobs (`num_minibatches=1`,
  `max_episode_steps=60`) for pipeline verification.

## 8. Reward

```
R_t = R_terminal,t + w_s * R_safety,t + w_p * R_progress,t + w_d * R_decision,t
```

- **Terminal**: success `+1.0`, collision `-1.0`, offroad `-1.0`, horizon
  truncation `-0.5`, none `0.0`.
- **Safety** (`weight=0.02`): target-front TTC/gap only
  (`ttc_danger_s=2.5`, `ttc_safe_s=9.0`, `gap_sufficient_m=20.0`).
- **Progress** (`weight=0.5`): merge-distance progress toward `merge_end_s`.
- **Decision** (`weight=0.02`): switching-only regularizer.

The legacy flat per-decision-step `decision_cost` term is present in
`configs/reward.yaml` only as a disabled (`enabled: false`) dataclass
field for backward field-compatibility; it always contributes exactly
`0.0` to the total and is excluded from `R_t` above.

## 9. Outputs

`outputs/` contains only generated artifacts, never runtime inputs:

```
outputs/
├── checkpoints/       # scripts/training/train_ppo.py, scripts/training/smoke_ppo.py
├── visualizations/     # scripts/visualization/visualize_ppo.py
└── metrics/
```

All three are git-ignored except a `.gitkeep` per directory. W&B local run
directories (`wandb/`) are also git-ignored.

## 10. Current Research Status

- Final MERGE Dataset: **complete / frozen** (TRAIN=1097, VALIDATION=388)
- Final Reward: **implemented**
- PPO pipeline (Dataset -> 14D Observation -> Reward -> PPO -> Checkpoint):
  **smoke validated**
- Frenet Planner + LTV-MPC downstream execution: **integrated**
- Full PPO training / hyperparameter tuning: **NOT completed**
- Formal final rule-based FSM baseline: **NOT implemented**

## 11. Development History

- **Dataset V1** (`merge_interaction_v2` / `DATASET_SCHEMA_V2`, CONFIRMED_MERGE-
  only contract) — superseded by the decision-context Dataset V2.
- **Dataset V2** (`MERGE_DATASET_SCHEMA = "merge_decision"`) — adopted as
  the final MERGE Dataset.
- **Reward V0** (flat per-decision-step `decision_cost`) — replaced.
- **Reward V1** (Terminal + Safety + Progress + Decision) — adopted as the
  final reward.
- Historical Phase/P5/P6 naming has been removed from the canonical runtime,
  configs, and user-facing entrypoints. Some dataset-construction utilities
  retain historical v1/v2/phase terminology where it is part of the frozen
  dataset reproduction chain.
