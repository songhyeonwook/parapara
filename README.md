# Learning Pinocchio + OpenArm Dance Mimicry

**Pinocchio** 강체동역학 라이브러리를 **OpenArm v1.0** 양팔 로봇으로 공부하고,
2D 춤 영상 하나를 주면 로봇이 따라 추는 모방(retargeting) 파이프라인을 구현하는 워크스페이스입니다.
GVHMR 3D 인식 → 제네릭 PK+GN 리타게팅 → 리듬 보존 리타이밍(QP) → LMA effort/space →
자기충돌 QP까지 한 명령으로 실행됩니다.

conda 환경 `wbc`(pinocchio, pybullet, mediapipe, scipy, proxsuite)와
`gvhmr`(torch, GVHMR 추론)를 사용합니다.

## ⚠️ 저장소에 포함되지 않는 것 (용량/라이선스)

| 경로 | 내용 | 받는 법 |
|---|---|---|
| `third_party/GVHMR` | GVHMR 모델·체크포인트 (~6GB) | [GVHMR](https://github.com/zju3dv/GVHMR) 클론 + 체크포인트 다운로드 |
| `third_party/aistpp` | AIST++ 멀티캠 영상 | [AIST Dance DB](https://aistdancedb.ongaaccel.jp) (재배포 불가) |
| `openarm_description/` | OpenArm URDF/메시 클론 | `openarm_custom/README.md` 참고 |
| `openarm/` | OpenArm 문서 repo 클론 | https://github.com/enactic/openarm |
| `video/` | 입력 영상·좌표 로그 | 각자 영상 사용 |
| `.env` | GEMINI_API_KEY | 직접 생성 |

---

## 📂 폴더 구조

```
pinocchio/
├── study/                  # Pinocchio 학습 스크립트 (01~06 순서대로)
│   ├── 01_kinematics.py        # 기구학 트리, 순기구학
│   ├── 02_lie_groups.py        # SE(3), Motion/Force, integrate/difference
│   ├── 03_jacobians.py         # 프레임 자코비안, V = J·q̇ 검증
│   ├── 04_inverse_kinematics.py# 양팔 CLIK (damped pseudo-inverse)
│   ├── 05_dynamics.py          # RNEA / ABA / CRBA, 중력보상
│   ├── 06_wbc.py               # Whole-Body Control (nullspace posture task)
│   └── load_v2.py              # URDF 로드 확인용
│
├── dance/                  # ⭐ 춤 모방 파이프라인 (메인)
│   ├── run_pipeline.py         # 통합 실행: 영상 → 로봇 춤 (한 방에)
│   ├── extract_skeleton.py     # 1) MediaPipe로 영상에서 스켈레톤 좌표 추출
│   ├── retarget_dance.py       # 2) 좌표 필터링 → WBC IK → 관절 궤적 생성
│   └── play_dance.py           # 3) 궤적 JSON을 PyBullet에서 재생
│
├── gemini_experiments/     # Gemini API 기반 실험 (VLA 스타일 접근)
│   ├── gemini_dance_generator.py     # 텍스트 프롬프트 → 춤 키프레임
│   ├── video_dance_retargeter.py     # 영상 업로드 → Gemini가 키프레임 생성
│   ├── gemini_coordinate_retargeter.py # 스켈레톤 좌표 → Gemini 리타겟팅
│   ├── gemini_vla_control.py         # 씬 이미지 기반 VLA 제어
│   └── scratch_test_api.py           # API 연결 테스트
│
├── tools/                  # 비디오/좌표 유틸리티
│   ├── slow_down_video.py          # 영상 2x 슬로우
│   ├── slow_down_coordinates.py    # 좌표 로그 N배 슬로우 (--factor)
│   └── convert_to_webm.py          # mp4 → webm 변환
│
├── research/               # 연구 산출물 (리듬 리타이밍 정식화, 깊이 검증)
│   ├── rhythm_retiming_formulation.md   # 수학 정식화 + 특허 클레임 초안
│   ├── compare_baselines.py             # 7개 방법 파레토 비교
│   ├── aist_calibration.py              # AIST++ 교차 뷰 깊이 검증/보정 연구
│   ├── aist_calibration_findings.md     # 결과 요약 (정적 보정 불필요 결론)
│   └── calibration_clip_protocol.md     # 1카메라 자가 캘리브레이션 촬영 절차
│
├── report/                 # 발표 자료 (PPT, 단계별 비교 영상, QA 리포트)
├── openarm_custom/         # OpenArm ROS2 커스텀 런치/노드 (적용법은 내부 README)
├── output/                 # 생성된 궤적 JSON, 캡처 이미지
├── video/                  # (제외) 입력 춤 영상, 좌표 로그
├── third_party/            # (제외) GVHMR, AIST++ 영상
├── openarm_description/    # (제외) OpenArm URDF/메시 clone — v1.0 URDF 사용
├── openarm/                # (제외) OpenArm 문서 repo clone
└── ros2_ws/                # ROS2 워크스페이스 (빌드 산출물 제외)
```

---

## 💃 춤 모방 파이프라인 사용법 (v2 — 권장)

**어떤 2D 춤 영상이든 명령 하나로** (GVHMR 기반, 품질 게이트·QA 리포트 내장):

```bash
conda run -n wbc python3 dance/pipeline2.py --video video/내영상.webm
# 완료 후 출력되는 ros2 launch 명령으로 RViz 재생
```

단계: 영상 정규화(60fps CFR·480p) → GVHMR(SMPL-X) 추론 → 좌표 변환 →
입력 품질 게이트(팔길이·지터) → 포즈히트 마이닝 + Viterbi + 리듬 QP +
충돌 QP → 궤적 저장 → QA 리포트(report/qa/<stem>_qa.png/json).
게이트 실패 시 이유와 함께 비정상 종료(경고는 exit 3).

---

## 💃 춤 모방 파이프라인 사용법 (v1 — MediaPipe 폴백)

```bash
# 영상 하나로 끝까지 (스켈레톤 추출 → 2x 슬로우 → WBC IK → PyBullet 재생)
conda run -n wbc python3 dance/run_pipeline.py --video video/my_dance.webm

# 좌표 로그가 이미 있으면 추출 생략
conda run -n wbc python3 dance/run_pipeline.py --skip-extract

# 궤적만 생성하고 재생은 생략 / 원래 속도로
conda run -n wbc python3 dance/run_pipeline.py --no-play --slow 1

# 저장된 궤적 재생만
conda run -n wbc python3 dance/play_dance.py --traj output/gemini_retargeted_trajectory.json
```

### 파이프라인 동작 원리

1. **extract_skeleton.py** — MediaPipe Pose(model_complexity=2)로 어깨/팔꿈치/손목 6개
   랜드마크의 world 좌표를 프레임별로 추출, 오버레이 영상과 좌표 로그 저장.
2. **slow_down_coordinates.py** — 프레임 복제로 모션을 N배 슬로우 (로봇 속도 한계 대응).
3. **retarget_dance.py** — 핵심 리타겟팅:
   - Despike(1 cm/frame 클램프) + zero-phase Butterworth(0.6 Hz)로 좌표 스무딩
   - MediaPipe 좌표계 → 로봇 좌표계 변환, 로봇 링크 길이(L1=0.228, L2=0.216)로 스케일
   - 팔꿈치+손목 4점 12D 태스크로 damped pseudo-inverse WBC IK
     (nullspace에 posture task로 스타일 유지, warm-start로 연속성 확보)
   - 관절 궤적에 다시 Butterworth(0.8 Hz) → 관절 한계 클램프 → JSON 저장
4. **play_dance.py** — 60 fps 궤적을 PyBullet POSITION_CONTROL로 재생.

---

## 📖 Pinocchio 핵심 개념 (study/)

| 스크립트 | 내용 |
|---|---|
| 01 | `buildModelFromUrdf`, `forwardKinematics`, `updateFramePlacements` |
| 02 | `SE3`, `Motion`, `Force`, `integrate`, `difference` |
| 03 | `computeJointJacobians`, `getFrameJacobian` (LOCAL / WORLD / LOCAL_WORLD_ALIGNED) |
| 04 | 양팔 스택 자코비안 CLIK: dq = Jᵀ(JJᵀ + λ²I)⁻¹ err |
| 05 | `rnea`(역동역학), `aba`(순동역학), `crba`(질량행렬), `nonLinearEffects` |
| 06 | WBC: 주 태스크 + nullspace projector P = I − J⁺J 로 자세 태스크 |

실행: `conda run -n wbc python3 study/01_kinematics.py` (02~06 동일)
