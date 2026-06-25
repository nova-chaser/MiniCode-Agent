from __future__ import annotations

import filecmp
import json
import locale
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .snapshots import SnapshotStore


_SKIP_DIRS = {
    ".git",
    ".minicode",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "bge-small-zh-v1.5",
}

_SKIP_SUFFIXES = {".pyc", ".pyo", ".onnx", ".safetensors"}


class WorkspaceSandbox:
    """Workspace-copy sandbox for isolated agent edits and test runs."""

    def __init__(self, workspace: str | Path = "."):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / ".minicode" / "sandboxes"
        self.manifest_path = self.root / "manifest.json"

    def create(self, label: str = "") -> dict[str, Any]:
        sandbox_id = uuid.uuid4().hex[:12]
        sandbox_root = self.root / sandbox_id
        sandbox_workspace = sandbox_root / "workspace"
        sandbox_workspace.mkdir(parents=True, exist_ok=True)

        copied = 0
        for src in self._iter_workspace_files():
            rel = src.relative_to(self.workspace)
            dst = sandbox_workspace / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1

        record = {
            "id": sandbox_id,
            "label": label,
            "created_at": time.time(),
            "workspace": str(sandbox_workspace),
            "status": "open",
            "copied_files": copied,
        }
        manifest = self._load_manifest()
        manifest.append(record)
        self._save_manifest(manifest)
        return record

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        records = self._load_manifest()
        records.sort(key=lambda r: r.get("created_at", 0), reverse=True)
        return records[:limit]

    def read_file(
        self,
        sandbox_id: str,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        target = self._sandbox_path(sandbox_id, path)
        content = target.read_text(encoding="utf-8")
        if start_line is None and end_line is None:
            return content
        lines = content.splitlines()
        start = max(1, int(start_line or 1))
        end = min(len(lines), int(end_line or len(lines)))
        if start > end:
            return f"Error: invalid line range {start}-{end} for {path}"
        width = len(str(end))
        return "\n".join(
            f"{line_no:>{width}} | {lines[line_no - 1]}"
            for line_no in range(start, end + 1)
        )

    def write_file(self, sandbox_id: str, path: str, content: str) -> dict[str, Any]:
        target = self._sandbox_path(sandbox_id, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"success": True, "path": path, "bytes": len(content.encode("utf-8"))}

    def run_command(self, sandbox_id: str, command: str, timeout: int = 30) -> dict[str, Any]:
        cwd = self._sandbox_workspace(sandbox_id)
        result = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=False,
            timeout=timeout,
        )
        stdout = _decode(result.stdout) if result.stdout else ""
        stderr = _decode(result.stderr) if result.stderr else ""
        return {
            "returncode": result.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    def diff(self, sandbox_id: str, limit: int = 80) -> dict[str, Any]:
        changed = self._changed_files(sandbox_id)
        return {
            "sandbox_id": sandbox_id,
            "changed_files": changed[:limit],
            "total_changed": len(changed),
        }

    def apply(self, sandbox_id: str) -> dict[str, Any]:
        changed = self._changed_files(sandbox_id)
        snapshots = []
        snap_store = SnapshotStore(self.workspace)
        sandbox_workspace = self._sandbox_workspace(sandbox_id)

        for item in changed:
            rel = item["path"]
            src = sandbox_workspace / rel
            dst = (self.workspace / rel).resolve()
            if not self._inside_workspace(dst):
                continue
            snap = snap_store.snapshot_file(dst, reason=f"sandbox_apply:{sandbox_id}")
            if snap:
                snapshots.append(snap.id)

            if item["status"] == "deleted":
                if dst.exists():
                    dst.unlink()
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        self._update_status(sandbox_id, "applied")
        return {
            "success": True,
            "sandbox_id": sandbox_id,
            "applied_files": [item["path"] for item in changed],
            "snapshots": snapshots,
        }

    def discard(self, sandbox_id: str) -> dict[str, Any]:
        root = self.root / sandbox_id
        if root.exists():
            shutil.rmtree(root)
        self._update_status(sandbox_id, "discarded")
        return {"success": True, "sandbox_id": sandbox_id, "status": "discarded"}

    def _changed_files(self, sandbox_id: str) -> list[dict[str, str]]:
        sandbox_workspace = self._sandbox_workspace(sandbox_id)
        real_files = {p.relative_to(self.workspace).as_posix(): p for p in self._iter_workspace_files()}
        sandbox_files = {
            p.relative_to(sandbox_workspace).as_posix(): p
            for p in self._iter_files(sandbox_workspace)
        }
        paths = sorted(set(real_files) | set(sandbox_files))
        changed = []
        for rel in paths:
            real = real_files.get(rel)
            sand = sandbox_files.get(rel)
            if real is None and sand is not None:
                changed.append({"path": rel, "status": "added"})
            elif real is not None and sand is None:
                changed.append({"path": rel, "status": "deleted"})
            elif real and sand and not filecmp.cmp(real, sand, shallow=False):
                changed.append({"path": rel, "status": "modified"})
        return changed

    def _iter_workspace_files(self):
        yield from self._iter_files(self.workspace)

    def _iter_files(self, root: Path):
        for path in root.rglob("*"):
            if path.is_dir():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in _SKIP_DIRS for part in rel_parts):
                continue
            if path.suffix in _SKIP_SUFFIXES:
                continue
            yield path

    def _sandbox_workspace(self, sandbox_id: str) -> Path:
        workspace = (self.root / sandbox_id / "workspace").resolve()
        if not workspace.exists():
            raise FileNotFoundError(f"Sandbox not found: {sandbox_id}")
        return workspace

    def _sandbox_path(self, sandbox_id: str, path: str) -> Path:
        workspace = self._sandbox_workspace(sandbox_id)
        target = (workspace / path).resolve()
        try:
            target.relative_to(workspace)
        except ValueError:
            raise ValueError("Sandbox path escapes sandbox workspace")
        return target

    def _inside_workspace(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.workspace)
            return True
        except ValueError:
            return False

    def _load_manifest(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_manifest(self, records: list[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _update_status(self, sandbox_id: str, status: str) -> None:
        records = self._load_manifest()
        for record in records:
            if record.get("id") == sandbox_id:
                record["status"] = status
                record["updated_at"] = time.time()
                break
        self._save_manifest(records)


def _decode(data: bytes) -> str:
    for enc in ["utf-8", locale.getpreferredencoding(), "gbk", "latin-1"]:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")
