"""OpenCode CLI adapter for AI Workflow Benchmark."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from awb.adapters.base import StreamEventCallback, ToolAdapter, ToolResult


class OpenCodeAdapter(ToolAdapter):
    """Adapter for OpenCode's non-interactive CLI mode."""

    name = "opencode"
    display_name = "OpenCode"
    _streams_events_inline = True

    def _get_cmd(self, prompt: str, max_turns: int) -> list[str]:
        return [
            "opencode",
            "run",
            "--format",
            "json",
            "--dangerously-skip-permissions",
            prompt,
        ]

    def _get_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["AWB_BENCHMARK"] = "1"
        for key in list(env):
            if key.startswith("CLAUDE"):
                del env[key]
        return env

    async def execute(
        self,
        prompt: str,
        workspace: Path,
        max_turns: int = 20,
        timeout_seconds: int = 1800,
        on_event: StreamEventCallback | None = None,
    ) -> ToolResult:
        cmd = self._get_cmd(prompt, max_turns)
        env = self._get_env()
        terminate = asyncio.Event()
        seen_tool_calls: set[str] = set()
        stream_events: list[dict] = []
        raw_lines: list[str] = []
        stderr_bytes = b""

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workspace,
                env=env,
            )
        except FileNotFoundError:
            return ToolResult(
                success=False,
                raw_output="opencode command not found",
                exit_code=127,
                tool_version="unknown",
            )

        async def _read_stdout() -> None:
            assert proc.stdout is not None
            while True:
                line_bytes = await proc.stdout.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode(errors="replace").strip()
                if not line:
                    continue
                raw_lines.append(line)
                with contextlib.suppress(json.JSONDecodeError):
                    raw_event = json.loads(line)
                    for event in self._normalize_event(raw_event, seen_tool_calls):
                        stream_events.append(event)
                        if on_event is not None and on_event(event) is False:
                            terminate.set()

        async def _read_stderr() -> bytes:
            assert proc.stderr is not None
            chunks = []
            while True:
                chunk = await proc.stderr.read(4096)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)

        read_task = asyncio.create_task(_read_stdout())
        stderr_task = asyncio.create_task(_read_stderr())
        terminate_task = asyncio.create_task(terminate.wait())

        try:
            done, _ = await asyncio.wait(
                {read_task, terminate_task},
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if terminate.is_set():
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
            elif not done or read_task not in done:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    success=False,
                    raw_output="\n".join(raw_lines),
                    stream_events=stream_events,
                    exit_code=124,
                    tool_version=self.get_version(),
                    model=self._extract_model(stream_events),
                )
            await proc.wait()
            stderr_bytes = await stderr_task
        finally:
            for task in (read_task, stderr_task, terminate_task):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

        stderr = stderr_bytes.decode(errors="replace")
        raw = "\n".join(raw_lines)
        if stderr:
            raw = f"{raw}\n{stderr}" if raw else stderr
        exit_code = proc.returncode or 0
        return ToolResult(
            success=exit_code == 0,
            raw_output=raw,
            stream_events=stream_events,
            exit_code=exit_code,
            tool_version=self.get_version(),
            model=self._extract_model(stream_events),
        )

    def _normalize_event(self, raw_event: dict, seen_tool_calls: set[str]) -> list[dict]:
        """Convert OpenCode JSON events into AWB's stream-event shape."""
        if not isinstance(raw_event, dict):
            return []

        event_type = raw_event.get("type")
        props = raw_event.get("properties") if isinstance(raw_event.get("properties"), dict) else {}
        events: list[dict] = []

        if event_type == "message.updated":
            info = props.get("info", {})
            if isinstance(info, dict) and info.get("role") == "assistant":
                usage = self._usage_from_tokens(info.get("tokens", {}))
                event: dict = {
                    "type": "result",
                    "usage": usage,
                    "total_cost_usd": info.get("cost", 0),
                }
                if info.get("modelID"):
                    event["model"] = self._model_name(info)
                events.append(event)

        elif event_type == "message.part.updated":
            part = props.get("part", {})
            if not isinstance(part, dict):
                return []
            part_type = part.get("type")
            if part_type == "tool":
                call_id = str(part.get("callID") or part.get("id") or "")
                if call_id and call_id in seen_tool_calls:
                    return []
                if call_id:
                    seen_tool_calls.add(call_id)
                events.append({"type": "tool_use", "name": part.get("tool", "unknown")})
            elif part_type == "step-finish":
                usage = self._usage_from_tokens(part.get("tokens", {}))
                message = {"usage": usage, "content": []}
                event = {"type": "assistant", "message": message, "cost_usd": part.get("cost", 0)}
                events.append(event)

        return events

    @staticmethod
    def _usage_from_tokens(tokens: object) -> dict[str, int]:
        if not isinstance(tokens, dict):
            return {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            }
        cache = tokens.get("cache", {}) if isinstance(tokens.get("cache"), dict) else {}
        return {
            "input_tokens": int(tokens.get("input") or 0),
            "output_tokens": int(tokens.get("output") or 0),
            "cache_read_input_tokens": int(cache.get("read") or 0),
            "cache_creation_input_tokens": int(cache.get("write") or 0),
        }

    @staticmethod
    def _model_name(info: dict) -> str:
        provider = info.get("providerID")
        model = info.get("modelID")
        if provider and model:
            return f"{provider}/{model}"
        return str(model or "")

    @classmethod
    def _extract_model(cls, events: list[dict]) -> str:
        for event in reversed(events):
            model = event.get("model")
            if model:
                return str(model)
        return ""

    def check_available(self) -> bool:
        return shutil.which("opencode") is not None

    def get_version(self) -> str:
        try:
            result = subprocess.run(
                ["opencode", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            version = result.stdout.strip() or result.stderr.strip()
            return f"opencode {version}" if version else "opencode unknown"
        except Exception:
            return "opencode unknown"

    def get_config_hash(self) -> str:
        hasher = hashlib.sha256()
        files = [
            Path.home() / ".config" / "opencode" / "opencode.json",
            Path.home() / ".config" / "opencode" / "opencode.jsonc",
            Path.home() / ".opencode" / "opencode.json",
            Path.home() / ".opencode" / "opencode.jsonc",
            Path.home() / ".opencode" / "package.json",
            Path.home() / ".opencode" / "package-lock.json",
        ]
        for path in files:
            if path.exists():
                hasher.update(str(path).encode())
                hasher.update(path.read_bytes())

        counts = {}
        for subdir in ["commands", "skills", "agents", "plugins"]:
            paths = [
                Path.home() / ".config" / "opencode" / subdir,
                Path.home() / ".opencode" / subdir,
            ]
            counts[subdir] = 0
            for directory in paths:
                if directory.exists():
                    counts[subdir] += sum(1 for path in directory.rglob("*") if path.is_file())
        hasher.update(json.dumps(counts, sort_keys=True).encode())
        return hasher.hexdigest()[:16]

    def supports_auth_check(self) -> bool:
        return True

    def check_auth(self) -> tuple[bool, str]:
        try:
            result = subprocess.run(
                ["opencode", "auth", "list"],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return True, ""

        output = f"{result.stdout}\n{result.stderr}".lower()
        if result.returncode != 0:
            return False, "OpenCode auth check failed. Run 'opencode auth login' first."
        if "0 credentials" in output or "no credentials" in output:
            return False, "OpenCode has no credentials. Run 'opencode auth login' first."
        return True, ""

    def supports_streaming(self) -> bool:
        return True
