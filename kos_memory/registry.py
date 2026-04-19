"""
Sprint 5: Project registry.

~/.kos-memory/registry.json maps project names → paths for cross-project
peek and import. Atomic writes via temp + os.replace.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from . import config


@dataclass
class ProjectEntry:
    id: str
    display_name: str
    root_path: str
    last_active: str


def _project_id(root: str | Path) -> str:
    norm = config.normalize_path(root)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def _load() -> dict:
    if not config.REGISTRY_PATH.exists():
        return {"schema_version": 1, "projects": []}
    try:
        return json.loads(config.REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"schema_version": 1, "projects": []}


def _save_atomic(data: dict) -> None:
    config.REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.REGISTRY_PATH.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp, config.REGISTRY_PATH)


def register(root: str | Path, display_name: str | None = None) -> ProjectEntry:
    root = Path(root).resolve()
    pid = _project_id(root)
    display = display_name or root.name

    data = _load()
    projects = data.get("projects", [])
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Upsert
    existing = next((p for p in projects if p.get("id") == pid), None)
    if existing:
        existing["last_active"] = now
        existing["display_name"] = display
        existing["root_path"] = str(root)
    else:
        projects.append({
            "id": pid, "display_name": display,
            "root_path": str(root), "last_active": now,
        })
    data["projects"] = projects
    _save_atomic(data)

    entry = next(p for p in projects if p["id"] == pid)
    return ProjectEntry(**entry)


def list_projects() -> list[ProjectEntry]:
    data = _load()
    return [ProjectEntry(**p) for p in data.get("projects", [])]


def resolve(name_or_id: str) -> ProjectEntry | None:
    """Fuzzy-resolve a project name. Matches display_name substring, then id."""
    projects = list_projects()
    lower = name_or_id.lower()

    # Exact id
    for p in projects:
        if p.id == name_or_id:
            return p

    # Exact display_name
    for p in projects:
        if p.display_name.lower() == lower:
            return p

    # Substring display_name
    matches = [p for p in projects if lower in p.display_name.lower()]
    if len(matches) == 1:
        return matches[0]

    # Substring root_path
    matches = [p for p in projects if lower in p.root_path.lower()]
    if len(matches) == 1:
        return matches[0]

    return None


def heartbeat(root: str | Path) -> None:
    """Cheap touch-call to update last_active."""
    register(root)
