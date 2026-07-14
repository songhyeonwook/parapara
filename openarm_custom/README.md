# openarm_custom — OpenArm ROS2 커스텀 파일

[enactic/openarm_description](https://github.com/enactic/openarm_description) 클론 위에
얹어 쓰는 커스텀 런치/노드 모음입니다 (클론 자체는 이 저장소에 포함하지 않음).

## 적용 방법

```bash
git clone https://github.com/enactic/openarm_description
cp -r openarm_custom/launch/*  openarm_description/launch/
cp -r openarm_custom/scripts/* openarm_description/scripts/
cp openarm_custom/rviz/bimanual.rviz openarm_description/rviz/
cd openarm_description && git apply ../openarm_custom/CMakeLists.patch
# ros2_ws/src 에 심볼릭 링크 후 colcon build
```

## 내용

- `launch/play_dance.launch.py` — 궤적 JSON 재생 + RViz (arm_type:=v10/v20 지원)
- `scripts/play_trajectory_node.py` — 200Hz /joint_states 퍼블리셔
- `launch,scripts/gemini_*` — Gemini API 실험 노드 (초기 접근)
- `launch/wave_demo.launch.py`, `scripts/wave_node.py` — 동작 확인용 데모
- `rviz/bimanual.rviz` — 양팔 표시 설정
- `CMakeLists.patch` — scripts 설치 규칙 추가분
