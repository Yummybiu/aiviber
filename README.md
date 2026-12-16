# AiViber

[![tests](https://github.com/Yummybiu/aiviber/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/aiviber/actions/workflows/tests.yml) · [离线演示](src/dual_ai_orchestrator/examples/autonomous_demo.py) · [MCP 接口](src/dual_ai_orchestrator/app/mcp_server.py) · [测试](tests/)

**一个模型执行任务，另一个模型复核。如果证据不足，下一轮该做什么？**

AiViber 将执行、复核和人工确认分开。复核者可以要求补充证据，调度器把修正意见传回执行者。需要人工确认的操作会暂停，并留下可以继续处理的记录。

## 两分钟跑完一次离线演示

使用 Python 3.11–3.13。安装后运行以下示例无需 API 密钥或联网。示例使用预设回复驱动实际调度逻辑，不调用付费模型。

```bash
git clone https://github.com/Yummybiu/aiviber.git
cd aiviber
python -m pip install -e ".[test]"
python -m dual_ai_orchestrator.examples.autonomous_demo
```

| 阶段 | 示例事件 | 下一步 |
|---|---|---|
| 执行 | 整理材料、检查已有证据 | 继续下一轮 |
| 复核 | 一条结论缺少对照实验 | 返回 `REQUEST_EVIDENCE` |
| 修正 | 执行者收到意见并补充材料 | 重新检查 |
| 人工决策 | 准备向外部发布文稿 | 返回 `ESCALATE_HUMAN`，记录事项并暂停 |

## 代码入口

| 关心的问题 | 实现与验证 |
|---|---|
| 谁决定下一步？ | [多轮调度](src/dual_ai_orchestrator/cognitive_plane/autonomous_driver.py) · [执行测试](tests/test_autonomous_driver.py) |
| 中断会不会留下半条记录？ | [SQLite 检查点](src/dual_ai_orchestrator/persistence/checkpoint_store.py) · [回滚与恢复测试](tests/test_checkpoint_store.py) |
| 如何隔离不同工作区？ | [MCP 服务](src/dual_ai_orchestrator/app/mcp_server.py) · [隔离测试](tests/test_mcp_project_isolation.py) |
| 如何继续之前的任务？ | [会话持久化测试](tests/test_autonomous_session_persistence.py) |

## 运行测试与本地面板

```bash
python -m pip install -e ".[test,server]"
python -m pytest tests -q
python -m dual_ai_orchestrator.app.unified_web
```

面板用于单人本机环境，保持监听回环地址。真实模型的凭据与费用取决于所选服务。不要把密钥、会话数据库或个人工作目录提交到仓库。

## English overview

AiViber coordinates an executor, reviewers and a human decision maker. The offline demo walks through an evidence request, a correction and an escalation using deterministic responses. Tests exercise checkpoint recovery, project isolation and decision routing.
