# AiViber

[![tests](https://github.com/Yummybiu/aiviber/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/aiviber/actions/workflows/tests.yml)

在 AiViber 里，一个 Agent 执行任务，另一个检查结果。每轮的工具调用和复核意见按项目记录，重新打开项目时可以从 SQLite 恢复进度。

## 本地运行

用 Python 3.11–3.13，在虚拟环境里安装。

```bash
git clone https://github.com/Yummybiu/aiviber.git
cd aiviber
python -m pip install -e .
python -m dual_ai_orchestrator.examples.autonomous_demo
```

[这个例子](src/dual_ai_orchestrator/examples/autonomous_demo.py)用预设的模型回复跑一遍调度流程，安装好依赖就能离线运行，不需要 API key。

例子里，现有结果不足以支持论文里的结论。日志中出现 `REQUEST_EVIDENCE` 后，下一轮会补做第三个目标域的消融实验。到发表这一步，调度器返回 `ESCALATE_HUMAN`，会话停在 `PAUSED`。示例用的是内存数据库，退出后不会留下待办。

## 接到自己的项目里

安装后执行 `aiviber` 可以打开本地面板，默认地址是 `http://127.0.0.1:8732`。换端口可以用 `aiviber --port 8733`。面板供本机使用，没有登录验证，请保持监听回环地址。

也可以从 MCP 客户端发起决策请求、查看和处理待办。下面是用 stdio 启动 [MCP 服务](src/dual_ai_orchestrator/app/mcp_server.py)的一种配置。

```json
{
  "mcpServers": {
    "aiviber": {
      "command": "python",
      "args": ["-m", "dual_ai_orchestrator.app.mcp_server"]
    }
  }
}
```

如果桌面客户端找不到模块，把 `command` 换成虚拟环境里 Python 的绝对路径。MCP 服务默认在工作目录创建 `aiviber.db`，也可以用 `AIVIBER_MCP_DB` 指定固定路径。请不要把会话数据库和模型密钥提交到版本库。

没设置 `DEEPSEEK_API_KEY` 时，服务仍能启动，也能处理人工待办，但 `request_decision` 的自动决策不可用。上面的离线例子不受影响。

## 开发

```bash
python -m pip install -e ".[test,server]"
python -m pytest tests -q
```

[调度循环](src/dual_ai_orchestrator/cognitive_plane/autonomous_driver.py)负责推进任务，[SQLite 检查点](src/dual_ai_orchestrator/persistence/checkpoint_store.py)保存中间状态。改动这两处时，可以单独跑[中断恢复](tests/test_autonomous_session_persistence.py)、[事务回滚](tests/test_checkpoint_store.py)和[项目隔离](tests/test_mcp_project_isolation.py)的测试。
