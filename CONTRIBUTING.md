# 贡献指南

## 环境

零第三方运行时依赖（`dependencies = []`）。开发和测试只需要 pytest：

```bash
python -m pip install -r requirements-dev.txt
```

## 跑测试

```bash
python -m pytest -q
# 或
make test
```

测试会**跑一次完整流水线**并把产物写进 `out/`（约 1 分钟，确定性）；
之后所有用例都走 `load_result` 从产物快速重建。`out/` 不入库。

## 改动纪律

1. **可复现优先。** 任何引入随机性的地方都必须走 `rng.py` 的
   `derive_seed` / `make_rng`，不要用内置 `hash()` 或全局 `random`。
2. **不静默降级。** 配置校验、未知度量名、`spec_id` 反序列化都选择抛错，
   而不是回退到默认值。新增分支时保持同一策略，并补一条测试钉住。
3. **不引入运行时依赖。** 线性代数与模型都在 `src/representationfactory/`
   里手写；`torch` 只作为可选的一致性对照 extra。
4. **改了产物口径就改版本。** 影响 `digest` / `CODE_VERSION` 的改动必须同步
   更新版本号，否则新旧结果会被当成同一批。

## 提交

- 一笔提交只做一件事，消息用 `type(scope): 说明` 的形式
  （`feat` / `fix` / `refactor` / `test` / `docs` / `chore` / `build` / `ci`）。
- 提交前至少跑一遍 `python -m pytest -q`。
