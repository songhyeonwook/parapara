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
- `sensor/realsense_d435.xacro` — 가슴 장착 RealSense D435 (프레임+비주얼)

## 가슴 RealSense D435 카메라 (실기 반영)

실기 v1 가슴에 단 RealSense D435를 시뮬에 반영. 자립형 매크로(외부 패키지
불필요, `realsense2_description` 없이 동작). 광학 프레임(depth/color + optical)은
REP-103 규약.

**적용 (RViz용 xacro + 실제 D435 메시):**
```bash
mkdir -p openarm_description/assets/sensor/realsense/meshes
cp openarm_custom/sensor/realsense_d435.xacro openarm_description/assets/sensor/realsense/
# 실제 RealSense D435 메시 (realsense2_description, Apache-2.0; ~16MB):
curl -sL -o openarm_description/assets/sensor/realsense/meshes/d435.dae \
  https://raw.githubusercontent.com/IntelRealSense/realsense-ros/ros2-development/realsense2_description/meshes/d435.dae
```
> 박스가 아니라 실제 D435 메시로 렌더됩니다. 메시(~16MB)는 저장소에 넣지
> 않고 위 curl로 받습니다.
`openarm_v1.0/urdf/openarm_v10.urdf.xacro`의 `</robot>` 직전에 추가:
```xml
<xacro:arg name="add_camera" default="true" />
<xacro:arg name="camera_xyz" default="0.12 0.0 0.82" />
<xacro:arg name="camera_rpy" default="0 0 0" />
<xacro:if value="$(arg add_camera)">
  <xacro:include filename="$(find openarm_description)/assets/sensor/realsense/realsense_d435.xacro"/>
  <xacro:realsense_d435 prefix="camera_" parent="openarm_body_link0">
    <origin xyz="$(arg camera_xyz)" rpy="$(arg camera_rpy)"/>
  </xacro:realsense_d435>
</xacro:if>
```
**정적 URDF (파이프라인/렌더용 `example/v1.urdf`)**: 같은 링크/조인트를
`</robot>` 직전에 직접 추가(카메라는 fixed 조인트라 nq 18 유지, IK/충돌 무영향).

**마운트 위치 조정**: `xyz=0.10 0 0.62, rpy=0 0 0` — "Optional Depth Camera" 위치(공식 제품 사진): 기둥 앞면, 어깨 바로 아래, 정면
(몸통 base 기준, x=앞, z=위, 어깨 z=0.698보다 위). 다른 실측/CAD 값이면
`camera_xyz`/`camera_rpy` (또는 v1.urdf의 `camera_mount_joint`) 만 바꾸면 됨.
프레임: `camera_link`(본체), `camera_depth_optical_frame`/`camera_color_optical_frame`
(인식 파이프라인이 쓸 광학 좌표계).
