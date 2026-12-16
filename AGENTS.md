# SuperMimic 实验工作区规则

- 实验脚本、配置、数据快照、缓存、日志、检查点和产物全部写入 `agent_ws/`。工作区根只保留本规则及用于忽略实验目录的 `.gitignore` 条目。
- `src/`、`tests/`、`pyproject.toml`、`uv.lock` 和 `/home/jyz/project/mjlab_research` 只读。运行命令前检查缓存、临时文件和输出位置；禁止通过链接或改写依赖绕过边界。
- 保留训练提交、依赖提交、镜像 digest、输入哈希、任务 ID 和 GPU UUID。GPU 作业经 lab-platform 准入，依照用户授权的卡数和阶段顺序执行。
- SwanLab 仅使用平台私有 secret。仓库、构建上下文、任务文件和产物均不含凭证。禁止 `git push`。
