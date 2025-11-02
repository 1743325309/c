# -*- coding: utf-8 -*-
"""
LLM 对话式 MCP 客户端（仅 dlc_init / dlc_bug_fix）
- stdio 启动 server.py
- 列工具 -> 交给 LLM 产出 JSON 计划 -> 执行 -> 回灌摘要 -> 直到完成
- 无 Key 自动回退启发式（在两件工具间二选一）
- 运行产物落盘 ./sessions/<SESSION_ID>/

用法：
  python agent.py "做 LYP 初始化，HBM 2.8，跑 abs"
  python agent.py "修复 RSYNC 失败，rdma_perf 报 -9"
  python agent.py @messages.json
"""

import os
import re
import sys
import json
import uuid
import typing as t
import requests
from pathlib import Path
from datetime import datetime

try:
    from fastmcp import Client
except Exception as e:
    raise RuntimeError("需要 fastmcp，请先 pip install fastmcp") from e

# ---------- 基础：落盘与输入 ----------
def _sid() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

def _mkdir_sessions() -> str:
    root = Path(__file__).parent / "sessions"
    root.mkdir(parents=True, exist_ok=True)
    d = root / (os.environ.get("SESSION_ID") or _sid())
    d.mkdir(parents=True, exist_ok=True)
    return str(d)

def _dump(path: str, data: t.Any) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def _read_msgs(argv: t.List[str]) -> t.List[dict]:
    if len(argv) < 2:
        return [{"role": "user", "content": "做 LYP 初始化，HBM 2.8，跑 abs。"}]
    arg = argv[1]
    if arg.startswith("@"):
        return json.loads(Path(arg[1:]).read_text(encoding="utf-8"))
    return [{"role": "user", "content": arg}]

# ---------- LLM 适配（OpenAI 兼容） ----------
class LLM:
    def __init__(self):
        self.key = os.environ.get("OPENAI_API_KEY", "").strip()
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    @property
    def ok(self) -> bool:
        return bool(self.key)

    def chat_json(self, messages: t.List[dict], temperature: float = 0.2) -> dict:
        url = f"{self.base}/chat/completions"
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "response_format": {"type": "json_object"}}
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        if r.status_code >= 400:
            raise RuntimeError(f"LLM API error: {r.status_code} {r.text[:200]}")
        txt = r.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(txt)
        except Exception:
            # 兼容被 ```json 包裹
            cleaned = txt.strip().strip("`")
            cleaned = re.sub(r"^json\n", "", cleaned, flags=re.I)
            return json.loads(cleaned)

# ---------- 规划提示词 ----------
SYS = """你是“工具编排助理”。只允许在这两个工具中选择一个执行：
- dlc_init
- dlc_bug_fix
必须输出 JSON（不要多余文本）：
{
  "action": "tool_call" | "final_answer",
  "tool": "dlc_init" | "dlc_bug_fix",
  "args": { ... },   // 仅使用该工具入参Schema允许的字段
  "reason": "简要说明"
}
当你认为任务已完成时，用 final_answer，并在 reason 给出简短总结。
"""

def _tools_brief(tools: t.List[dict]) -> str:
    # 只保留这两件工具的信息给 LLM
    keep = []
    for t1 in tools:
        if t1.get("name") in {"dlc_init", "dlc_bug_fix"}:
            keep.append({
                "name": t1.get("name"),
                "description": (t1.get("description") or "").strip(),
                "inputSchema": t1.get("inputSchema") or {}
            })
    return json.dumps(keep, ensure_ascii=False, indent=2)

def _planner_msgs(user_msgs: t.List[dict], tools: t.List[dict], last_summary: str = "") -> t.List[dict]:
    condensed = "\n".join(f"[{m['role']}] {m.get('content','')}" for m in user_msgs if m.get("content"))
    block = f"""用户对话（压缩）：
{condensed}

可用工具（仅两件）：
{_tools_brief(tools)}
"""
    if last_summary:
        block += f"\n上一步执行结果摘要：\n{last_summary}\n"
    return [{"role": "system", "content": SYS}, {"role": "user", "content": block}]

# ---------- Schema 过滤 ----------
def _filter_args(tool: dict, args: dict) -> dict:
    props = (tool.get("inputSchema") or {}).get("properties") or {}
    allowed = set(props.keys())
    return {k: v for k, v in (args or {}).items() if k in allowed}

# ---------- 无 Key 回退（仅两件工具） ----------
def _fallback_decide(tools: t.List[dict], user_msgs: t.List[dict]) -> t.Tuple[str, dict]:
    text = " ".join(m.get("content", "") for m in user_msgs)
    def has(p: str) -> bool:
        return re.search(p, text, flags=re.I) is not None

    # 先判断是否是“修复类”
    if has(r"修复|报错|错误|失败|rsync|ahb|no such device|rev ff|virtual|region 0"):
        name = "dlc_bug_fix"
        args: dict = {}
        if has(r"rsync|rdma.*(-9|-15)"):
            args["fix_id"] = "rdma_-9_-15"
        elif has(r"no such device|dlcd"):
            args["fix_id"] = "no_such_device_dlcd"
        elif has(r"write.*ahb.*-2"):
            args["fix_id"] = "ahb_write_ret_-2"
        elif has(r"bluejay.*Failed to read AHB"):
            args["fix_id"] = "bluejay_failed_read_ahb"
        elif has(r"Region 0.*256M.*Virtual"):
            args["fix_id"] = "region0_256M_virtual"
        elif has(r"rev\s*ff"):
            args["fix_id"] = "rev_ff"
        return name, args

    # 否则默认初始化
    name = "dlc_init"
    args: dict = {}
    m = re.search(r"(HBM|频率|clk)[^\d]*(\d+(?:\.\d+)?)", text, flags=re.I)
    if m:
        args["hbm_clk"] = m.group(2)
    if has(r"\blyp8\b|外环"):
        args["lyp_mode"] = "lyp8"
    elif has(r"\blyp4\b|内环"):
        args["lyp_mode"] = "lyp4"
    if has(r"\babs\b"):
        args["run_tests"] = "abs"
    elif has(r"matmul"):
        args["run_tests"] = "matmul"
    m2 = re.search(r"tpu[^\d]*([\d,]+)", text, flags=re.I)
    if m2:
        args["tpu_indices"] = m2.group(1)
    return name, args

# ---------- 执行结果摘要 ----------
def _summarize(res: dict, max_len=1000) -> str:
    keep = {
        "ok": res.get("ok"),
        "returncode": res.get("returncode"),
        "cmd": res.get("cmd"),
        "log_path": res.get("log_path"),
        "duration_s": res.get("duration_s"),
    }
    s = json.dumps(keep, ensure_ascii=False)
    return s if len(s) <= max_len else s[:max_len] + "...(truncated)"

# ---------- 主流程 ----------
def main(argv: t.List[str]) -> int:
    session_dir = _mkdir_sessions()
    user_msgs = _read_msgs(argv)
    _dump(os.path.join(session_dir, "input_messages.json"), user_msgs)

    # 启动/连接 MCP server
    server_py = os.path.join(Path(__file__).parent, "server.py")
    client = Client(command=[sys.executable, server_py], mode="stdio", name="dlc-tools-client")

    tools = client.list_tools()
    # 只保留两件工具的可见信息
    tools = [t1 for t1 in tools if t1.get("name") in {"dlc_init", "dlc_bug_fix"}]
    _dump(os.path.join(session_dir, "available_tools.json"), [
        {"name": t1.get("name"), "description": t1.get("description"), "inputSchema": t1.get("inputSchema")}
        for t1 in tools
    ])

    llm = LLM()
    MAX_STEPS = 3
    step = 0
    last_summary = ""

    # 无 Key：回退一次
    if not llm.ok:
        name, args = _fallback_decide(tools, user_msgs)
        args["messages"] = user_msgs
        args["log_dir"] = session_dir
        _dump(os.path.join(session_dir, "decision_fallback.json"), {"tool": name, "args": args})
        print(f"[fallback] {name} {args}")
        res = client.call_tool(name, args)
        _dump(os.path.join(session_dir, "result.json"), res)
        print(f"OK={res.get('ok')} RC={res.get('returncode')} LOG={res.get('log_path')}")
        return 0 if res.get("ok") else 2

    while step < MAX_STEPS:
        step += 1
        msgs = _planner_msgs(user_msgs, tools, last_summary)
        plan = llm.chat_json(msgs, temperature=0.1)
        _dump(os.path.join(session_dir, f"plan_step{step}.json"), plan)

        action = plan.get("action")
        if action == "final_answer":
            _dump(os.path.join(session_dir, "final_answer.json"), plan)
            print("[planner] 完成：", plan.get("reason", "done"))
            return 0

        if action != "tool_call":
            print("[planner] 非法 action：", action)
            return 1

        tool_name = plan.get("tool")
        if tool_name not in {"dlc_init", "dlc_bug_fix"}:
            print("[planner] 不允许的工具：", tool_name)
            return 1

        tool = next((t1 for t1 in tools if t1.get("name") == tool_name), None)
        if not tool:
            print("[planner] 工具不存在：", tool_name)
            return 1

        args_llm = plan.get("args") or {}
        args = _filter_args(tool, args_llm)
        args["messages"] = user_msgs
        args["log_dir"] = session_dir
        _dump(os.path.join(session_dir, f"decision_step{step}.json"), {"tool": tool_name, "args_from_llm": args_llm, "args_filtered": args})

        print(f"[step {step}] 执行：{tool_name} {args}")
        res = client.call_tool(tool_name, args)
        _dump(os.path.join(session_dir, f"result_step{step}.json"), res)
        print(f"[step {step}] OK={res.get('ok')} RC={res.get('returncode')} LOG={res.get('log_path')}")

        last_summary = _summarize(res)
        if res.get("ok"):
            last_summary += "\n_hints: 步骤成功，可考虑结束。"

    print("[planner] 达到步骤上限仍未完成，停止。")
    return 1

if __name__ == "__main__":
    sys.exit(main(sys.argv))
