# 迁移记录

- 插件以 Google DeepMind Robotics v0.1.13 为基线，提交标识见 [upstream.lock.json](../upstream.lock.json)。运动规划、抓取、RGB 定位和模型审计脚本保留来源声明。技能入口改为 Codex 可调用的本地工作流。[原始插件](https://github.com/google-deepmind/robotics-antigravity-plugin/tree/0f640d8622c5d6335f068927d68a25958d0dda9a)
- SO-101 仿真模型及其许可证随插件打包。安装后自动解开到当前项目，避免仿真运行时依赖 GitHub 下载。模型来自 MuJoCo Menagerie 的锁定提交。[SO-101 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/robotstudio_so101)
- SO-101 示例复用上游的射线平面定位和关节轨迹重采样。在已知工作台和两个方块的场景中，运动采用顶抓和抬高越障的固定阶段，加上每阶段的逆运动学。轨迹从抓取准备姿态开始，通过物理接触完成抬起与释放。程序用实测姿态、接触及方块是否完整落入盒内验证结果。
- SO-101 的视觉双入口适配已包含在示例中。FR3 的 Gemini 接口迁移、其余 MuJoCo API 技能、其他机器人型号、实机控制和远程市场分发属于后续工作。

## 本地回归

运行 `uv run --locked python -m unittest discover -s tests -v` 可验证抓放、回放数据和观测校验。真实 Codex 看图和交互窗口使用 [运行说明](usage.md) 中的命令单独验证。

## 当前验证结果

- Codex CLI 已注册本地市场并安装插件，从装有插件的新会话中读取了 setup 技能。
- MuJoCo 3.17.0 的红方块回归覆盖 10 个固定种子。挡板移动后的抓放、修改图片后的响应拒绝、目标缺失以及回放数据检查均已通过。
- `--live` 在 MuJoCo 3.17.0 下验证通过。`--live studio` 在独立的 Python 3.12 / MuJoCo Studio 4.0.1 环境下验证通过，使用 Studio 的 OpenGL 软件呈现模式。
- Codex CLI 在未配置 Gemini 密钥的运行中成功识别过红方块。重复请求出现过服务连接失败，当前会话看图入口可在已有截图上继续执行。

## Franka Panda

- 与 SO-101 共用目标识别、视觉伺服和回放路径。使用来自同一 MuJoCo Menagerie 锁定提交的 Panda 模型，打包原始许可证，在运行场景中配置腕部相机、末端站点和重力补偿。 [上游模型](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/franka_emika_panda)
