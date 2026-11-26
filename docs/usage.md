# 运行与预览

## 通过 Codex 操作

在 Codex 中打开工作项目并开启新会话。安装步骤见 [README](../README.md)。项目可以是本仓库，也可以是已安装插件的其他本地目录。

输入“用 Codex Robotics 运行 Franka Panda。让红方块移动 8 毫米，开启视觉伺服和实时 3D 预览，抓取并保存回放”。Codex 会准备依赖、查看截图并启动仿真。运行期间可以在弹出的窗口中旋转、缩放视角。窗口关闭时，仿真继续完成并保存结果。

## 在终端运行

以下示例从本仓库根目录执行，使用 uv 创建项目内的 Python 环境。

```sh
uv sync --locked --extra video
PLUGIN="$PWD/plugins/codex-robotics"
PY="$PWD/.venv/bin/python"
DEMO="$PLUGIN/examples/pick_and_place/demo.py"

"$PY" "$PLUGIN/scripts/doctor.py" --robot panda --fetch-model
"$PY" "$DEMO" run --robot panda --target red --seed 0 --live --video
```

`run` 和 `capture` 支持 `--robot panda` 和 `--robot so101`，默认使用 SO-101。`execute` 从观测文件读取已选机械臂。

要在其他项目使用已安装的插件，把 `PLUGIN` 设为安装结果中显示的插件目录，再在目标项目中运行 `UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --project "$PLUGIN" --locked --extra video`。环境、模型缓存和输出写入目标项目。

`--live` 启动 MuJoCo 自带的本地交互式窗口。窗口按仿真时间更新实际执行状态。无图形桌面的机器可以省略 `--live`，生成截图、指标和视频。

有兼容的 MuJoCo Studio Python 环境时，可使用 `--live studio` 在 Studio 窗口预览。Studio 与默认 MuJoCo 3.17.0 环境分开安装，并在 Linux 上使用 OpenGL 软件呈现模式。使用单独的 Python 3.12 环境安装 `mujoco-studio==4.0.1`、`numpy`、`opencv-python-headless`、`pillow`、`pyopengl`、`glfw`，以及可选的 `imageio-ffmpeg`，再用该环境的 Python 执行同一脚本。验证结果见 [迁移记录](migration.md)。

## 把图像判断交给 Codex

```sh
RUN=$("$PY" "$DEMO" capture --seed 0 --query 'Which cube is red?')
"$PY" "$DEMO" vision "$RUN"
"$PY" "$DEMO" execute "$RUN" --live --video
```

`vision` 将仿真截图和问题交给已登录的 Codex CLI。下游程序校验图像和场景的哈希、响应的观测标识与目标颜色，再依据相机标定和 OpenCV 算出抓取位置。当前聊天中已查看截图时，由 Codex 执行 `answer "$RUN" --target red` 写入观察结果。直接指定颜色并运行 `run` 时，日志将后端记录为 `explicit-target`。

使用 `--barrier-y 0.0125` 可改变挡板位置，单位为米。修改场景后重新执行 `capture` 或 `run`，让新配置与观测对应。

## 用腕部相机边看边抓

为 `run` 或 `execute` 加上 `--servo`，即可在下降过程中读腕部相机的新画面并纠偏。可以复用上一节的 `RUN`，也可以直接运行：

```sh
"$PY" "$DEMO" run --robot panda --target red --servo --target-shift-mm 8 --live --video
```

Panda 使用 MuJoCo Menagerie 的七轴机械臂和双指夹爪，场景按 Panda 的可达性布置，并在夹爪处加装模拟 RGB-D 相机。作为对照，也可以用同一命令的 `--robot so101` 跑 SO-101。

此例在对准过程中沿工作台 Y 轴移动方块 8 毫米。视觉伺服每隔 80 毫秒仿真时间读取一帧模拟 RGB-D，以标定参数和顶面轮廓估计位置与朝向。方块有四重旋转对称，记录的偏航角以 90° 为周期，控制器按位置纠偏。连续丢失目标时停止对准，夹爪保持张开。

`result.json` 的 `visual_servo` 字段记录对准结果和横向误差，`servo_trace.json` 保存每帧位姿和耗时，`servo_wrist.png` 保存最后一帧腕部画面。这条流程使用仿真深度和已知方块尺寸。仿真时钟的采样间隔可复现，实际耗时取决于机器性能。

## 查看结果

每次运行在项目的 `runs/<id>/` 保存相机截图、场景和请求。完成后保存指标 `result.json`、最终截图 `result.png`、轨迹 `trajectory.npz` 和可选视频 `replay.mp4`。

用 `"$PY" "$PLUGIN/examples/pick_and_place/replay.py" "$RUN"` 打开已有轨迹并交互查看。增加 `--once` 可只播放一次。回放使用原始场景和模型缓存，移动运行目录时需保留场景引用的相对路径。
