---
name: so101-arm
description: 控制 SO101 六轴机械臂和 USB 相机。支持关节读取、移动、夹爪控制和相机拍照、色块检测。触发关键词：机械臂、手臂、夹爪、抓取、方块、识别、home、回零、关节、姿态、arm、gripper、grasp、block
version: 0.1.0
author: dorarobotics
robot_type: so101-arm
required_safety_tier: safe_motion
hardware_requirements: /dev/tty.usbmodem* (Feetech STS3215 servos ID 1-6), USB 2.0 Camera (ffmpeg AVFoundation index 1)
---

# SO101 Arm + Camera Skill

六轴机械臂（SO101）和 USB 相机控制。机械臂由 6 个飞特 STS3215 舵机驱动，通过串口直接控制。

## 机械臂关节

| ID | 名称 | 功能 | 单位 |
|----|------|------|------|
| 1 | shoulder_pan | 肩部旋转 | 度 |
| 2 | shoulder_lift | 肩部抬升 | 度 |
| 3 | elbow_flex | 肘部弯曲 | 度 |
| 4 | wrist_flex | 腕部弯曲 | 度 |
| 5 | wrist_roll | 腕部旋转 | 度 |
| 6 | gripper | 夹爪 | 0=闭合, 70=张开 |

## Home 位置（抓取预备姿态）

shoulder_pan: -3.60, shoulder_lift: -1.93, elbow_flex: 7.52
wrist_flex: 81.05, wrist_roll: -2.86, gripper: 20

## 典型操作流程

### 一键抓取（推荐）

当用户说"抓取黄色方块"、"捡起红色方块"等，直接调用：

```
grasp_block {"color": "yellow"}
```

该工具会自动执行完整流程：
1. 张开夹爪
2. 拍照识别方块像素位置
3. 通过手眼标定 + 正逆运动学计算世界坐标（Z 固定 -10cm）
4. 移动夹爪到方块上方
5. 闭合夹爪（到 20，避免堵转）等待 5 秒
6. 回到 home 位置（夹爪保持闭合）

然后调用 `gripper {"action": "open"}` 释放方块。

### 手动逐步操作

1. `move_home` — 回安全位姿
2. `detect_blocks` — 识别色块
3. `gripper {"action": "open"}` — 张开夹爪
4. `move_to` — 移动到目标
5. `gripper {"action": "close"}` — 闭合
6. `move_home` — 抬起

## 相机预览

`preview_camera` 会打开一个独立的 OpenCV 窗口，实时显示：
- USB 相机画面（640x480@30fps）
- 检测到的色块标注（颜色框 + 标签）
- 当前画面中的色块计数
- 按 'q' 键或关闭窗口即可停止，也可通过 `stop_preview` 工具关闭

## 安全

- `required_safety_tier: safe_motion`
- `estop` 会立即关闭所有舵机扭矩，机械臂会失力下垂
- estop 后需物理扶正机械臂，再调用 `move_home` 恢复
