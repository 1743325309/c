# -*- coding: utf-8 -*-
"""
MCP 服务器（stdio，仅两件工具）
- dlc_init: 执行初始化脚本 dlc_tools/dlc_init.sh
- dlc_bug_fix: 执行修复脚本 dlc_tools/dlc_bug_fix.sh
- 子进程流式写日志，返回统一结果结构
"""

import os
import sys
import json
import time
import shlex
import signal
import typing as t
import subprocess
from datetime import datetime

try:
    from fastmcp import FastMCP
except Exception as e:
    raise RuntimeError("未找到 fastmcp，请先 pip install fastmcp") from e

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def _ensure_exec(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"脚本不存在：{path}")
    st = os.stat(path)
    if not (st.st_mode & 0o111):
        os.chmod(path, st.st_mode | 0o111)

def _mk_log(prefix: str, log_dir: t.Optional[str]) -> str:
    if not log_dir:
        log_dir = os.path.join(BASE_DIR, "sessions", datetime.now().strftime("%Y%m%d-%H%M%S"))
    _ensure_dir(log_dir)
    ts = datetime.now().strftime("%H%M%S")
    return os.path.join(log_dir, f"{prefix}{ts}.log")

def _run_streaming(cmd: str, log_path: str, timeout_s: int = 0) -> dict:
    """
    流式运行命令，将输出写入 log_path；若 STREAM_LOG=1，同步镜像到服务端 stderr。
    """
    _ensure_dir(os.path.dirname(log_path))
    mirror = os.environ.get("STREAM_LOG", "1") == "1"

    started = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"=== CMD ===\n{cmd}\n=== START @ {datetime.now().isoformat()} ===\n")
        lf.flush()

        args = shlex.split(cmd)
        proc = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, universal_newlines=True,
        )

        try:
            for line in proc.stdout:
                lf.write(line)
                if mirror:
                    sys.stderr.write(line)
                lf.flush()
            returncode = proc.wait(timeout=timeout_s if timeout_s and timeout_s > 0 else None)
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGKILL)
            returncode = 124
            lf.write("\n[timeout] 进程超时，已终止。\n")
        finally:
            finished = time.time()
            lf.write(f"=== END @ {datetime.now().isoformat()} ===\n")

    return {
        "ok": (returncode == 0),
        "returncode": returncode,
        "log_path": log_path,
        "started_at": datetime.fromtimestamp(started).isoformat(),
        "finished_at": datetime.fromtimestamp(finished).isoformat(),
        "duration_s": round(finished - started, 3),
    }

mcp = FastMCP("dlc-tools")

@mcp.tool()
def dlc_init(
    image_date: t.Optional[str] = None,
    hbm_clk: t.Union[str, float, None] = "2.8",
    lyp_mode: t.Literal["lyp4", "lyp8", "none"] = "lyp4",
    run_tests: t.Literal["none", "abs", "matmul"] = "none",
    tpu_indices: t.Optional[str] = None,
    log_dir: t.Optional[str] = None,
    timeout_s: int = 0,
    messages: t.Optional[t.List[dict]] = None,
) -> dict:
    """
    运行 DLC 初始化脚本（示例）
    """
    script = os.path.join(BASE_DIR, "dlc_tools", "dlc_init.sh")
    _ensure_exec(script)
    log_path = _mk_log("dlc_init_", log_dir)

    if messages:
        with open(os.path.join(os.path.dirname(log_path), "messages.json"), "w", encoding="utf-8") as f:
            f.write(json.dumps(messages, ensure_ascii=False, indent=2))

    cmd_parts = [script]
    if image_date:
        cmd_parts += ["-i", str(image_date)]
    if hbm_clk:
        cmd_parts += ["-g", str(hbm_clk)]
    if lyp_mode == "lyp4":
        cmd_parts += ["--lyp4"]
    elif lyp_mode == "lyp8":
        cmd_parts += ["--lyp8"]
    if run_tests == "abs":
        cmd_parts += ["--test-abs"]
    elif run_tests == "matmul":
        cmd_parts += ["--test-matmul"]
    if tpu_indices:
        cmd_parts += ["-t", tpu_indices]

    cmd = " ".join(shlex.quote(x) for x in cmd_parts)
    res = _run_streaming(cmd, log_path, timeout_s=timeout_s)
    res.update({"cmd": cmd})
    return res

@mcp.tool()
def dlc_bug_fix(
    fix_id: t.Literal[
        "rdma_-9_-15",
        "no_such_device_dlcd",
        "ahb_write_ret_-2",
        "bluejay_failed_read_ahb",
        "region0_256M_virtual",
        "rev_ff"
    ] = "rdma_-9_-15",
    log_dir: t.Optional[str] = None,
    timeout_s: int = 0,
    messages: t.Optional[t.List[dict]] = None,
) -> dict:
    """
    运行常见故障修复脚本（示例），通过 fix_id 选择具体分支
    """
    script = os.path.join(BASE_DIR, "dlc_tools", "dlc_bug_fix.sh")
    _ensure_exec(script)
    log_path = _mk_log("dlc_fix_", log_dir)

    if messages:
        with open(os.path.join(os.path.dirname(log_path), "messages.json"), "w", encoding="utf-8") as f:
            f.write(json.dumps(messages, ensure_ascii=False, indent=2))

    cmd = f"{shlex.quote(script)} --fix {shlex.quote(fix_id)}"
    res = _run_streaming(cmd, log_path, timeout_s=timeout_s)
    res.update({"cmd": cmd})
    return res

if __name__ == "__main__":
    # 与 fastmcp.Client 配套：stdio 运行
    mcp.run("stdio")
