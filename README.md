# Codex Robotics

内部测试版 v1.3

在 Codex 中运行 SO-101 或 Franka Panda 机械臂仿真，观察实时 3D 动作，检查抓取接触和方块落点。插件由 Google DeepMind Robotics 适配而来，提供可重复运行的 MuJoCo 示例。

## 安装和使用

在本仓库中添加本地插件目录并安装插件。

```sh
codex plugin marketplace add .
codex plugin add codex-robotics@codex-robotics-local
```

打开新 Codex 会话，输入下面的示例。首次运行需要本地 Python 3.10+、uv 和 Linux 图形环境。插件会把仿真环境建立在当前项目中。

> 用 Codex Robotics 运行 Franka Panda 示例。让红方块移动 8 毫米，开启视觉伺服和实时 3D 预览，把方块放入盒中并保存回放。

真实看图由当前 Codex 会话或已登录的 Codex CLI 完成。这个示例流程无需 Gemini API 密钥。

- [本地命令、实时预览与回放](docs/usage.md)
- [上游版本和迁移进度](docs/migration.md)
- [方案设计](docs/design.md)
