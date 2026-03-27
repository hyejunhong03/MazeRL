# MazeRL

# RL Maze Explorer

절차적 생성 미로 환경에서 강화학습 에이전트가 커리큘럼 학습을 통해 점점 어려운 미로를 풀어나가는 프로젝트입니다.

## 주요 특징

- **절차적 미로 생성**: 재귀적 백트래킹(랜덤 DFS) 알고리즘으로 매번 새로운 미로 생성
- **커리큘럼 학습**: 5×5 → 7×7 → 9×9 → 11×11 단계적 난이도 상승
- **PPO (Proximal Policy Optimization)**: Actor-Critic, GAE, Clipped Surrogate 구현
- **다양한 알고리즘 실험**: PPO, DQN+PER, PPO+LSTM 비교 분석
- **시각화**: 보상 곡선, 성공률, 미로 풀이 경로, 가치 함수 히트맵, 정책 맵

## 실험 결과

| 알고리즘 | 5×5 | 7×7 | 9×9 | 11×11 |
|----------|-----|-----|-----|-------|
| **PPO v3 (MLP)** | **100%** | **~100%** | **~70%** | **~50%** |
| DQN + PER | 100% | ~96% | ~0% | ~0% |
| PPO + LSTM | 100% | ~76% | ~2% | ~0% |

> PPO + MLP 3층이 이 환경에서 가장 효과적. 자세한 실험 기록은 [EXPERIMENTS.md](EXPERIMENTS.md) 참고.

### PPO v3 결과 시각화

<p align="center">
  <img src="results/maze_rl_results_v3.png" width="800">
</p>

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
# PPO (최고 성능)
python3 maze_rl_project.py

# DQN + PER 실험
python3 maze_dqn_project.py

# PPO + LSTM 실험
python3 maze_ppo_lstm_project.py
```

결과는 `results/` 폴더에 시각화 이미지(.png)와 모델 가중치(.pt)로 저장됩니다.

## 프로젝트 구조

```
maze/
├── maze_rl_project.py          # PPO v3 (메인)
├── maze_dqn_project.py         # Dueling Double DQN + PER
├── maze_ppo_lstm_project.py    # PPO + LSTM
├── EXPERIMENTS.md              # 실험 기록
└── results/                    # 결과 (시각화, 모델)
```

## 핵심 교훈

- **전역 관측 + MLP**가 소규모 미로에서 가장 효율적. CNN/LSTM은 이 규모에서 오버헤드만 증가
- **PPO의 온폴리시 학습**이 커리큘럼 전환에 안정적 (DQN은 리플레이 버퍼 간섭 문제)
- **엔트로피 보너스 증가**(0.02→0.05)와 **LR 감소**가 큰 미로 학습에 효과적
