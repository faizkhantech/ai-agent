"""File tools confined to a sandbox workspace directory."""

from __future__ import annotations

from pathlib import Path

from ai_agent.tools.base import Tool, ToolError

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 1_000_000


class Workspace:
    """Resolves agent-supplied paths and refuses anything outside the root."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, relative: str) -> Path:
        if not relative or relative.strip() == "":
            raise ToolError("path must not be empty")
        candidate = Path(relative)
        if candidate.is_absolute():
            raise ToolError("absolute paths are not allowed; use a path relative to the workspace")
        resolved = (self.root / candidate).resolve()
        if resolved != self.root and not resolved.is_relative_to(self.root):
            raise ToolError(f"path {relative!r} escapes the workspace")
        return resolved

    def display(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."


def file_tools(workspace: Workspace) -> list[Tool]:
    def read_file(args: dict) -> str:
        path = workspace.resolve(args["path"])
        if not path.is_file():
            raise ToolError(f"file not found: {args['path']}")
        data = path.read_bytes()
        if len(data) > MAX_READ_BYTES:
            raise ToolError(f"file is {len(data)} bytes; the limit is {MAX_READ_BYTES}")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError("file is not valid UTF-8 text") from exc

    def write_file(args: dict) -> str:
        content: str = args["content"]
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_WRITE_BYTES:
            raise ToolError(f"content is {len(encoded)} bytes; the limit is {MAX_WRITE_BYTES}")
        path = workspace.resolve(args["path"])
        if path.is_dir():
            raise ToolError(f"{args['path']} is a directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.get("append"):
            with path.open("a", encoding="utf-8") as fh:
                fh.write(content)
        else:
            path.write_text(content, encoding="utf-8")
        return f"wrote {len(encoded)} bytes to {workspace.display(path)}"

    def list_files(args: dict) -> str:
        directory = workspace.resolve(args.get("path") or ".")
        if not directory.is_dir():
            raise ToolError(f"not a directory: {args.get('path')}")
        entries = sorted(directory.rglob("*")) if args.get("recursive") else sorted(directory.iterdir())
        lines = []
        for entry in entries[:500]:
            suffix = "/" if entry.is_dir() else f"  ({entry.stat().st_size} bytes)"
            lines.append(workspace.display(entry) + suffix)
        return "\n".join(lines) if lines else "(empty)"

    path_prop = {"type": "string", "description": "Path relative to the workspace root."}
    return [
        Tool(
            name="read_file",
            description="Read a UTF-8 text file from the sandbox workspace.",
            input_schema={
                "type": "object",
                "properties": {"path": path_prop},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=read_file,
        ),
        Tool(
            name="write_file",
            description=(
                "Write a UTF-8 text file in the sandbox workspace, creating parent directories. "
                "Overwrites by default; set append to true to append instead."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": path_prop,
                    "content": {"type": "string", "description": "Text to write."},
                    "append": {"type": "boolean", "description": "Append instead of overwrite."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=write_file,
        ),
        Tool(
            name="list_files",
            description="List files in a workspace directory (default: the workspace root).",
            input_schema={
                "type": "object",
                "properties": {
                    "path": path_prop,
                    "recursive": {"type": "boolean", "description": "Include nested files."},
                },
                "additionalProperties": False,
            },
            handler=list_files,
        ),
    ]
