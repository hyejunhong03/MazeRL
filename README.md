# MazeRL

절차적 생성 미로 환경에서 강화학습 에이전트가 커리큘럼 학습을 통해 점점 어려운 미로를 풀어나가는 프로젝트입니다.

## 주요 특징

- **절차적 미로 생성**: 재귀적 백트래킹(랜덤 DFS) 알고리즘으로 매번 새로운 미로 생성
- **커리큘럼 학습**: 5×5 → 7×7 → 9×9 → 11×11 단계적 난이도 상승
- **PPO (Proximal Policy Optimization)**: Actor-Critic, GAE, Clipped Surrogate 구현
- **다양한 알고리즘 실험**: PPO, DQN+PER, PPO+LSTM 비교 분석
- **시각화**: 보상 곡선, 성공률, 미로 풀이 경로, 가치 함수 히트맵, 정책 맵

## 실험 결과

고정 테스트 세트(perfect, 크기별 200개), seed 3~4개, 최종 모델 기준 성공률(평균 ± 표준편차):

| 방법 | 전문가 라벨 | 9×9 | 11×11 (greedy) | 11×11 (sampled) |
|------|------|-----|-----|-------|
| PPO v3 (MLP 3층) | – | 0% | 0% | 1±1% |
| BC, 시연 1000개/크기 | 8.6만 | 83±4% | 2±1% | 44±4% |
| BC, 시연 4000개/크기 | 34만 | **100%** | **34±6%** | **79±2%** |
| DAgger (BC-1000에서 시작) | 34.7만 | 97±5% | 23±1% | 55±2% |
| 무작위 정책 | – | 4% | 1% | – |
| BFS oracle | – | 100% | 100% | – |

5×5·7×7은 모든 모방학습 방법에서 100%.

- BFS 전문가 시연을 모방한 BC가 PPO를 크게 앞선다. PPO는 9×9 이상에서 무작위 정책과 비슷하다.
- 같은 라벨 예산이면 DAgger보다 전문가 시연을 더 모으는 쪽이 나았다.
- 이전 README에 적혀 있던 "PPO v3 9×9 ~70%, 11×11 ~50%"는 재현되지 않았고, 커밋된 결과 그림(9×9 4%, 11×11 2%)과도 맞지 않아 수정했다.
- 자세한 설정과 해석은 [EXPERIMENTS.md](EXPERIMENTS.md) 참고.

### 평가 지표

`evaluate.py`로 계산한다. 학습 중 성공률이 아니라, 학습이 끝난 정책을 고정 미로에서 평가한다.

| 지표 | 정의 |
|------|------|
| Success | 제한 스텝(`size²×3`) 안에 골에 도달한 비율 |
| SPL | Success weighted by Path Length. 최단 경로 대비 효율 (벽 충돌도 스텝에 포함) |
| Collisions | 에피소드당 벽 충돌 횟수 |
| Path ratio | 성공한 에피소드의 (실제 스텝 / 최단 경로) |

테스트 세트는 두 가지다. `perfect`는 학습 분포와 같은 DFS 완전 미로이고, `loops10`은 내부 벽의 10%를 뚫어 경로가 여러 개인 미로다.

## 환경

### 관측 (Observation)
미로 격자를 1차원으로 펼친 벡터. 벽(1), 통로(0), 에이전트(2), 골(3)을 0~1로 정규화.

### 행동 (Action)
4방향 이동: 상(0), 하(1), 좌(2), 우(3)

### 보상 (Reward)
| 이벤트 | 보상 |
|--------|------|
| 골 도달 | +10.0 + maze_size |
| 벽 충돌 | -0.2 |
| 매 스텝 | -0.05 + 거리 변화 보상 |

## 실행 방법

### 요구사항
- Python 3
- PyTorch
- NumPy
- Matplotlib

### 설치 및 실행

```bash
pip install torch numpy matplotlib
```

```bash
# PPO 학습 + 고정 테스트 세트 평가 (seed별)
python3 train_ppo.py --seed 0

# BFS 전문가 → BC(시연 1000/2000/4000개) + DAgger (seed별)
python3 train_imitation.py --seed 0

# 체크포인트 / oracle / 무작위 정책 평가
python3 evaluate.py --policy ppo --ckpt runs/ppo_seed0/model.pt --sample --test-set loops10
python3 evaluate.py --policy oracle

# seed 간 평균 ± 표준편차
python3 summarize.py runs/ppo_seed*/eval_perfect_sampled.json

# 기존 실험 스크립트 (결과 그림 생성)
python3 maze_rl_project.py        # PPO v3
python3 maze_dqn_project.py       # DQN + PER
python3 maze_ppo_lstm_project.py  # PPO + LSTM

# 테스트
python3 -m pytest -q tests
```

결과는 `results/` 폴더에 시각화 이미지(.png)와 모델 가중치(.pt)로 저장됩니다.

## 프로젝트 구조

```
MazeRL/
├── mazerl/
│   ├── env.py              # MazeEnv (모든 스크립트 공용), BFS 거리
│   ├── ppo.py              # Actor-Critic, GAE, PPO, 커리큘럼 학습 루프
│   ├── imitation.py        # BFS 전문가 라벨, Behavior Cloning, DAgger
│   └── evaluation.py       # 고정 테스트 세트, 정책 래퍼, 지표
├── train_ppo.py            # seed별 학습 + 평가 → runs/ppo_seed<N>/
├── train_imitation.py      # BC / DAgger 학습 + 평가 → runs/{bc*,dagger}_seed<N>/
├── evaluate.py             # 체크포인트 / oracle / random 평가
├── summarize.py            # seed 간 집계
├── tests/                  # 환경 호환성, 테스트 세트, 지표 검증
├── data/                   # 고정 테스트 미로 (test_perfect, test_loops10)
├── maze_rl_project.py      # PPO v3 실험 + 결과 그림
├── maze_dqn_project.py     # Dueling Double DQN + PER
├── maze_ppo_lstm_project.py# PPO + LSTM
├── EXPERIMENTS.md          # 실험 기록 (재현 검증 포함)
└── results/                # 기존 결과 그림, 모델
```

## 현재까지의 관찰

- 전역 관측 PPO는 9×9 이상에서 무작위 정책 수준이다. 커리큘럼 후반 학습이 앞 단계 성능도 지운다.
- 모방학습의 병목은 처음 보는 미로에 대한 일반화다. 전문가 데이터를 늘리면 11×11 성능이 꾸준히 오른다.
- 결정론적(greedy) 정책은 벽에 부딪히면 같은 관측을 받아 무한 반복한다. 그래서 평가는 greedy와 sampled를 모두 보고한다.
- perfect 미로에서만 학습한 정책은 루프 있는 미로로 잘 일반화되지 않는다.
