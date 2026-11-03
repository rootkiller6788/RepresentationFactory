# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.1.0] - 2026-11-03

### 新增

- 手写微型 transformer 的两个标本：`constructive`（结构已知）与 `random`（随机权重对照）。
- 逐层线性探针（`cluster` / `similarity` / `geometry`），输出 `form` / `role` / `topic` 三条曲线。
- 48 个观测配置（2 模型 × 2 池化 × 3 相似度 × 2 划分 × 2 降维）与单变量消融。
- 内容寻址的版本（`Version.version_id`），同一份配置重跑得到同一份产物。
- 只读子命令：`capture / project / similarity / probe / curve / graph / compare / explain / list / dag / version`。
- 单文件 HTML 可视化（`visualize`）与随产物落盘的 Markdown 报告。
