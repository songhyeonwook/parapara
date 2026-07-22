# interact — 사람이 말한 동작을 로봇이 수행

자연어 명령(한/영) → **Gemini가 판단** → OpenArm v1 스킬 선택·파라미터화 →
편안함 IK로 궤적 생성 → RViz 실행. 2단계(사람-소통)의 첫 걸음.

## 대화 (권장) — 로봇과 계속 얘기하기

```bash
cd ~/pinocchio/interact
./converse.sh              # 지속 RViz 창 + 터미널 채팅 프롬프트
```

RViz의 로봇은 **계속 서 있고**, 당신이 말할 때마다 반응한 뒤 rest로 돌아와
다음 말을 기다립니다. 대화 문맥을 기억하고, 그냥 대답만 하거나·되묻거나·
동작 1개·여러 동작을 이어서 하는 걸 스스로 고릅니다.

```
🧑 you> 안녕
🤖  안녕하세요!            · performing: wave
🧑 you> 왼손으로 저기 물건 집어
🤖  집을게요.             · performing: pick
🧑 you> 좋아, 인사하고 박수 쳐
🤖  네!                   · performing: wave -> clap
🧑 you> 뭐 할 수 있어?
🤖  손 흔들기, 박수, 물건 집기 같은 걸 할 수 있어요.   (동작 없음)
```

동작이 바뀌는 방식: 매 턴 v1 궤적을 `output/live_trajectory.json`에 원자적으로
덮어쓰면, 지속 실행 중인 `play_trajectory_node`가 이를 **hot-swap**(파일 변경
감지 → 현재 자세에서 부드럽게 이어 재생)합니다. RViz는 재실행되지 않습니다.

## 한 명령 (단발)

```bash
./say.sh "wave hello with your right hand"
./say.sh "왼손으로 앞에 있는 물건을 집어"
```

## 구성

- `command_to_action.py` — Gemini가 단발 명령을 `{skill, params, say}`로 해석
  (`GEMINI_API_KEY` 없거나 실패 시 키워드 폴백으로 오프라인 동작).
- `converse.py` — **대화 루프**: 대화 히스토리를 담아 Gemini가 `{say, actions[]}`
  선택 → 여러 동작을 하나의 v1 궤적으로 이어 붙여 live 파일에 기록.
- `skills.py` — 손-공간 파라미터 스킬 라이브러리 + 태스크→관절 궤적 빌더.
  모든 스킬이 편안함 IK(`dance/ik_dense`)로 풀려 로봇 자연 워크스페이스 안에서 동작.
- `run_command.py` — 단발 오케스트레이터 (`--play`로 RViz까지).
- `openarm_description/scripts/play_trajectory_node.py` — trajectory 파일을 watch,
  변경 시 부드럽게 리로드 + 비루프 종료 시 마지막 자세 유지(멈춤 없음).

## 스킬 (Gemini가 여기서 고름)

| 스킬 | 설명 |
|---|---|
| home | 편한 자세로 |
| raise_arm / raise_both | 팔 들기 |
| wave / beckon | 인사 / 이리와 |
| point {front,up,left,right,down} | 가리키기 |
| clap | 박수 |
| reach {target} | 손을 특정 위치로 |
| pick {target} | 물건 집어 들기 (그리퍼) |
| give | 앞으로 내밀고 놓기 |

base 좌표계: x=앞, y=왼쪽, z=위 (m). 어깨 도달 ~0.45m.

## 설계 노트 (CEM 방향과의 관계)

지금은 **스킬 라우팅**(LLM이 정해진 스킬 중 선택). 다음 단계로,
`research/expressive_manipulation_proposal.md`의 표현 불변량·인간 결합을
스킬 실행에 결합 → 같은 "집어"라도 상황·상대에 맞춰 표현이 달라지는 방향.
지각(카메라)이 붙으면 target을 말이 아니라 인식으로 채운다.
