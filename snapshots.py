from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SnapshotRecord:
    id: str
    path: str
    existed: bool
    backup_path: str
    created_at: float
    reason: str = ""


class SnapshotStore:
    """File-level snapshots for rolling back agent writes."""

    def __init__(self, workspace: str | Path = "."):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / ".minicode" / "snapshots"
        self.manifest_path = self.root / "manifest.json"

    def snapshot_file(self, path: str | Path, reason: str = "") -> SnapshotRecord | None:
        target = Path(path)
        if not target.is_absolute():
            target = (self.workspace / target).resolve()
        if not self._inside_workspace(target):
            return None

        rel = target.relative_to(self.workspace).as_posix()
        self.root.mkdir(parents=True, exist_ok=True)
        record_id = uuid.uuid4().hex[:12]
        backup_rel = f"{record_id}/{_safe_name(rel)}"
        backup_path = self.root / backup_rel
        backup_path.parent.mkdir(parents=True, exist_ok=True)

        existed = target.exists()
        if existed:
            shutil.copy2(target, backup_path)
        else:
            backup_path.write_text("", encoding="utf-8")

        record = SnapshotRecord(
            id=record_id,
            path=rel,
            existed=existed,
            backup_path=backup_rel,
            created_at=time.time(),
            reason=reason,
        )
        manifest = self._load_manifest()
        manifest.append(record.__dict__)
        self._save_manifest(manifest)
        return record

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        records = self._load_manifest()
        records.sort(key=lambda r: r.get("created_at", 0), reverse=True)
        return records[:limit]

    def rollback(self, snapshot_id: str = "latest") -> dict[str, Any]:
        records = self._load_manifest()
        if not records:
            return {"success": False, "message": "No snapshots available."}

        if snapshot_id == "latest":
            record = max(records, key=lambda r: r.get("created_at", 0))
        else:
            matches = [r for r in records if r.get("id") == snapshot_id]
            if not matches:
                return {"success": False, "message": f"Snapshot not found: {snapshot_id}"}
            record = matches[0]

        target = (self.workspace / record["path"]).resolve()
        if not self._inside_workspace(target):
            return {"success": False, "message": "Snapshot target is outside workspace."}

        if record.get("existed"):
            backup = self.root / record["backup_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, target)
            action = "restored"
        else:
            if target.exists():
                target.unlink()
            action = "deleted_new_file"

        return {
            "success": True,
            "id": record["id"],
            "path": record["path"],
            "action": action,
        }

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


def _safe_name(path: str) -> str:
    digest = hashlib.sha1(path.encode("utf-8")).hexdigest()[:10]
    name = path.replace("/", "__").replace("\\", "__").replace(":", "_")
    return f"{digest}__{name}"
