"""Knowledge base client for lxe/inference-optimization (local SQLite FTS5, markdown fallback, or HTTP API)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_NESTED_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*\s*:")
_MAPPING_ITEM_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:(?:\s+(.*))?$")

# Dropped from queries so a natural-language sentence does not OR-match on filler words.
_STOPWORDS = frozenset(
    "a an and are as at be because been but by can do does for from has have if in into is it its "
    "may more most no not of on or our so than that the their then there these this those to was we "
    "were when which while will with without would".split()
)



class TechniqueHit(BaseModel):
    id: str
    name: str
    category: str
    summary: str
    hardware: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    source: str
    body: str | None = None


def _unquote(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('\\"', '"').replace("\\n", "\n")
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter subset used in lxe/inference-optimization technique files without PyYAML."""
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized.strip()

    end_idx = normalized.find("\n---", 4)
    if end_idx == -1:
        return {}, normalized.strip()

    fm_text = normalized[4:end_idx]
    body_start = end_idx + 4
    if body_start < len(normalized) and normalized[body_start] == "\n":
        body_start += 1
    body = normalized[body_start:].strip()

    data: dict[str, Any] = {}
    current_key: str | None = None
    last_field = ""
    is_list = False
    is_block_scalar = False

    for line in fm_text.split("\n"):
        if not line.strip():
            continue
        if not line[0].isspace():
            if ":" not in line:
                current_key = None
                continue
            key, rest = line.split(":", 1)
            key = key.strip()
            val = rest.strip()
            is_list = False
            is_block_scalar = False
            if val == "[]":
                data[key] = []
                current_key = None
            elif val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                data[key] = [_unquote(item) for item in inner.split(",") if item.strip()]
                current_key = None
            elif val in ("", ">", "|", ">-", "|-"):
                data[key] = ""
                current_key = key
                is_block_scalar = val != ""
            else:
                data[key] = val
                current_key = key
        elif current_key is not None:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))
            if stripped.startswith("- ") and indent <= 2:
                if not isinstance(data.get(current_key), list):
                    data[current_key] = []
                is_list = True
                item = stripped[2:].strip()
                m = _MAPPING_ITEM_RE.match(item)
                if m:  # list of mappings, e.g. "- project: muse-kernel"
                    last_field = m.group(1)
                    data[current_key].append({last_field: m.group(2) or ""})
                else:
                    data[current_key].append(_unquote(item))
            elif is_list:
                items = data[current_key]
                if indent <= 2 or not items:
                    continue
                if isinstance(items[-1], dict):
                    m = _MAPPING_ITEM_RE.match(stripped)
                    if m:
                        last_field = m.group(1)
                        items[-1][last_field] = m.group(2) or ""
                    elif items[-1].get(last_field):
                        items[-1][last_field] = f"{items[-1][last_field]} {stripped}"
                elif not _NESTED_KEY_RE.match(stripped):
                    items[-1] = f"{items[-1]} {stripped}"
            else:
                if not is_block_scalar and data[current_key] == "" and _NESTED_KEY_RE.match(stripped):
                    # Nested mapping (e.g., lineage: {origin: ...}); skip.
                    current_key = None
                    continue
                if data[current_key]:
                    data[current_key] = f"{data[current_key]} {stripped}"
                else:
                    data[current_key] = stripped

    for k, v in list(data.items()):
        if isinstance(v, str):
            data[k] = _unquote(v)
        elif isinstance(v, list):
            data[k] = [
                {f: _unquote(x) for f, x in item.items()} if isinstance(item, dict) else item for item in v
            ]

    return data, body


def _tokenize(query: str) -> list[str]:
    """Lowercased search terms with stopwords removed (order kept, duplicates dropped)."""
    terms = (tok.lower() for tok in _TOKEN_RE.findall(query))
    return list(dict.fromkeys(t for t in terms if t not in _STOPWORDS))


def _project_names(raw: Any) -> list[str]:
    """Project names from a ``projects`` value: a list of ``{"project": ...}`` mappings or of strings."""
    if not isinstance(raw, list):
        return []
    names = []
    for item in raw:
        name = item.get("project") if isinstance(item, dict) else item
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return list(dict.fromkeys(names))


def _excluded(hit: TechniqueHit, exclude_ids: frozenset[str], exclude_projects: frozenset[str]) -> bool:
    return hit.id in exclude_ids or not exclude_projects.isdisjoint(hit.projects)


def _placeholders(values: Iterable[Any]) -> str:
    return ", ".join("?" for _ in values)


class LxeKnowledgeBase:
    """Read-only search & lookup client for the lxe/inference-optimization catalog.

    Backend priority:
    1. Local SQLite FTS5 catalog (`<local_repo>/browser/.generated/catalog.sqlite`) when present.
    2. Local markdown frontmatter scan (`<local_repo>/techniques/*/*.md`) when `local_repo` exists.
    3. Live HTTP API (`https://inference-optimization.lxe.co/api/techniques`) via `httpx`.
    """

    def __init__(
        self,
        local_repo: str | None = None,
        api_base: str = "https://inference-optimization.lxe.co/api",
        timeout: float = 10.0,
        http_client: httpx.Client | None = None,
        exclude_ids: set[str] | frozenset[str] | None = None,
        exclude_projects: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.local_repo: Path | None = Path(local_repo) if local_repo is not None else None
        self.api_base: str = api_base.rstrip("/")
        self.timeout: float = timeout
        self._http_client: httpx.Client | None = http_client
        self._md_cache: list[TechniqueHit] | None = None
        # Default exclusions applied to every search (e.g. to keep eval answer keys out of retrieval).
        self.exclude_ids: frozenset[str] = frozenset(exclude_ids or ())
        self.exclude_projects: frozenset[str] = frozenset(exclude_projects or ())

    @property
    def _sqlite_path(self) -> Path | None:
        if self.local_repo is None:
            return None
        candidate = self.local_repo / "browser" / ".generated" / "catalog.sqlite"
        return candidate if candidate.is_file() else None

    @property
    def _techniques_dir(self) -> Path | None:
        if self.local_repo is None:
            return None
        candidate = self.local_repo / "techniques"
        return candidate if candidate.is_dir() else None

    def search(
        self,
        query: str,
        hardware: str | None = None,
        category: str | None = None,
        limit: int = 5,
        exclude_ids: set[str] | frozenset[str] | None = None,
        exclude_projects: set[str] | frozenset[str] | None = None,
    ) -> list[TechniqueHit]:
        """Search techniques; ``exclude_*`` are unioned with the instance defaults.

        Exclusions are applied before the result limit, so up to ``limit`` clean hits come back.
        A ``project`` exclusion matches a technique's primary project or any project it lists.
        A non-empty query with no searchable terms (punctuation or stopwords only) returns ``[]``.
        """
        if limit <= 0:
            return []
        kwargs: dict[str, Any] = {
            "query": query,
            "hardware": hardware,
            "category": category,
            "limit": limit,
            "exclude_ids": self.exclude_ids | frozenset(exclude_ids or ()),
            "exclude_projects": self.exclude_projects | frozenset(exclude_projects or ()),
        }
        if query.strip() and not _tokenize(query):
            return []

        if self._sqlite_path is not None:
            return self._search_sqlite(self._sqlite_path, **kwargs)
        if self._techniques_dir is not None:
            return self._search_markdown(self._techniques_dir, **kwargs)
        return self._search_api(**kwargs)

    def get(self, technique_id: str) -> TechniqueHit | None:
        if not technique_id:
            return None

        if self._sqlite_path is not None:
            return self._get_sqlite(self._sqlite_path, technique_id)

        if self._techniques_dir is not None:
            return self._get_markdown(self._techniques_dir, technique_id)

        return self._get_api(technique_id)

    # --- Local SQLite FTS5 backend ---

    def _connect_sqlite(self, db_path: Path) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def _row_to_hit(
        self,
        row: sqlite3.Row,
        include_body: bool = False,
    ) -> TechniqueHit:
        meta = json.loads(row["metadata"])
        hw_raw = meta.get("hardware")
        hardware = [str(x) for x in hw_raw] if isinstance(hw_raw, list) else []
        body = str(row["body"]) if include_body and "body" in row.keys() else None
        primary = [str(row["project"])] if row["project"] else []
        return TechniqueHit(
            id=str(row["id"]),
            name=str(row["name"]),
            category=str(row["category"]),
            summary=str(row["summary"]),
            hardware=hardware,
            projects=list(dict.fromkeys([*primary, *_project_names(meta.get("projects"))])),
            source="local_sqlite",
            body=body,
        )

    def _search_sqlite(
        self,
        db_path: Path,
        query: str,
        hardware: str | None,
        category: str | None,
        limit: int,
        exclude_ids: frozenset[str],
        exclude_projects: frozenset[str],
    ) -> list[TechniqueHit]:
        terms = _tokenize(query)
        where_clauses: list[str] = []
        base_args: list[Any] = []

        if category:
            where_clauses.append("techniques.category = ? COLLATE NOCASE")
            base_args.append(category)

        if hardware:
            hw_like = f"%{hardware.lower()}%"
            where_clauses.append(
                "("
                "EXISTS (SELECT 1 FROM technique_tags tt "
                "WHERE tt.technique_id = techniques.id AND tt.kind = 'hardware' "
                "AND (tt.tag = ? COLLATE NOCASE OR lower(tt.tag) LIKE ?)) "
                "OR EXISTS (SELECT 1 FROM json_each(techniques.metadata, '$.hardware') je "
                "WHERE lower(je.value) LIKE ?)"
                ")"
            )
            base_args.extend([hardware, hw_like, hw_like])

        # Exclusions live in SQL, before LIMIT, so excluded rows never consume top-k slots.
        if exclude_ids:
            ids = sorted(exclude_ids)
            where_clauses.append(f"techniques.id NOT IN ({_placeholders(ids)})")
            base_args.extend(ids)
        if exclude_projects:
            projects = sorted(exclude_projects)
            marks = _placeholders(projects)
            where_clauses.append(
                f"techniques.project NOT IN ({marks}) "
                "AND NOT EXISTS (SELECT 1 FROM json_each(techniques.metadata, '$.projects') je "
                f"WHERE json_extract(je.value, '$.project') IN ({marks}))"
            )
            base_args.extend([*projects, *projects])

        columns = (
            "SELECT techniques.id, techniques.name, techniques.category, "
            "techniques.summary, techniques.project, techniques.metadata "
        )

        def _where(*extra: str) -> str:
            clauses = [*where_clauses, *extra]
            return f" WHERE {' AND '.join(clauses)}" if clauses else ""

        with closing(self._connect_sqlite(db_path)) as con:
            if not terms:
                sql = (
                    f"{columns}FROM techniques{_where()} "
                    "ORDER BY techniques.name COLLATE NOCASE, techniques.id LIMIT ?"
                )
                rows = con.execute(sql, [*base_args, limit]).fetchall()
                return [self._row_to_hit(r, include_body=False) for r in rows]

            def _run_fts(joiner: str) -> list[sqlite3.Row]:
                fts_expr = f" {joiner} ".join(f'"{t}"' for t in terms)
                sql = (
                    f"{columns}FROM technique_fts JOIN techniques ON techniques.id = technique_fts.id"
                    f"{_where('technique_fts MATCH ?')} "
                    "ORDER BY bm25(technique_fts, 0, 8, 5, 3, 2, 1), "
                    "techniques.name COLLATE NOCASE, techniques.id LIMIT ?"
                )
                return con.execute(sql, [*base_args, fts_expr, limit]).fetchall()

            rows = _run_fts("AND")
            if not rows and len(terms) > 1:
                rows = _run_fts("OR")

            # Fallback to literal substring on search_text if FTS tokenization missed something
            if not rows:
                sql = (
                    f"{columns}FROM techniques{_where('instr(lower(techniques.search_text), ?) > 0')} "
                    "ORDER BY techniques.name COLLATE NOCASE, techniques.id LIMIT ?"
                )
                rows = con.execute(sql, [*base_args, query.strip().lower(), limit]).fetchall()

            return [self._row_to_hit(r, include_body=False) for r in rows]

    def _get_sqlite(self, db_path: Path, technique_id: str) -> TechniqueHit | None:
        with closing(self._connect_sqlite(db_path)) as con:
            row = con.execute(
                "SELECT id, name, category, summary, project, metadata, body FROM techniques WHERE id = ?",
                (technique_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_hit(row, include_body=True)

    # --- Local Markdown fallback backend ---

    def _load_markdown_entries(self, techniques_dir: Path) -> list[TechniqueHit]:
        if self._md_cache is not None:
            return self._md_cache

        entries: list[TechniqueHit] = []
        for md_path in sorted(techniques_dir.glob("*/*.md")):
            try:
                raw = md_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            fm, body = _parse_frontmatter(raw)
            tech_id = str(fm.get("id") or md_path.stem)
            name = str(fm.get("name") or tech_id)
            category = str(fm.get("category") or md_path.parent.name)
            summary = str(fm.get("summary") or "")
            hw_val = fm.get("hardware")
            if isinstance(hw_val, list):
                hardware = [str(x) for x in hw_val]
            elif isinstance(hw_val, str) and hw_val:
                hardware = [hw_val]
            else:
                hardware = []

            entries.append(
                TechniqueHit(
                    id=tech_id,
                    name=name,
                    category=category,
                    summary=summary,
                    hardware=hardware,
                    projects=_project_names(fm.get("projects")),
                    source="local_markdown",
                    body=body,
                )
            )

        self._md_cache = entries
        return entries

    def _search_markdown(
        self,
        techniques_dir: Path,
        query: str,
        hardware: str | None,
        category: str | None,
        limit: int,
        exclude_ids: frozenset[str],
        exclude_projects: frozenset[str],
    ) -> list[TechniqueHit]:
        entries = self._load_markdown_entries(techniques_dir)
        cat_lower = category.lower() if category else None
        hw_lower = hardware.lower() if hardware else None

        filtered: list[TechniqueHit] = []
        for entry in entries:
            if _excluded(entry, exclude_ids, exclude_projects):
                continue
            if cat_lower and entry.category.lower() != cat_lower:
                continue
            if hw_lower and not any(hw_lower in h.lower() for h in entry.hardware):
                continue
            filtered.append(entry)

        terms = _tokenize(query)
        if not terms:
            ordered = sorted(filtered, key=lambda e: (e.name.lower(), e.id))
            return [e.model_copy(update={"body": None}) for e in ordered[:limit]]

        scored_all: list[tuple[int, str, TechniqueHit]] = []
        scored_any: list[tuple[int, str, TechniqueHit]] = []

        for entry in filtered:
            id_l = entry.id.lower()
            name_l = entry.name.lower()
            summary_l = entry.summary.lower()
            hw_l = " ".join(entry.hardware).lower()
            body_l = (entry.body or "").lower()

            score = 0
            matched_terms = 0
            for term in terms:
                term_score = 0
                if term in name_l:
                    term_score += 8
                if term in id_l:
                    term_score += 6
                if term in summary_l:
                    term_score += 5
                if term in hw_l:
                    term_score += 3
                if term in body_l:
                    term_score += 1
                if term_score > 0:
                    matched_terms += 1
                    score += term_score

            if matched_terms == 0:
                continue
            if matched_terms == len(terms):
                scored_all.append((-score, entry.name.lower(), entry))
            else:
                scored_any.append((-score, entry.name.lower(), entry))

        chosen = scored_all if scored_all else scored_any
        chosen.sort(key=lambda item: (item[0], item[1], item[2].id))
        return [
            item[2].model_copy(update={"body": None}) for item in chosen[:limit]
        ]

    def _get_markdown(
        self, techniques_dir: Path, technique_id: str
    ) -> TechniqueHit | None:
        for entry in self._load_markdown_entries(techniques_dir):
            if entry.id == technique_id:
                return entry.model_copy()
        return None

    # --- Live HTTP API backend ---

    def _api_item_to_hit(
        self, item: dict[str, Any], include_body: bool = False
    ) -> TechniqueHit:
        hw_raw = item.get("hardware")
        hardware = [str(x) for x in hw_raw] if isinstance(hw_raw, list) else []
        primary = [str(item["project"])] if item.get("project") else []
        body = (
            str(item["body"])
            if include_body and item.get("body") is not None
            else None
        )
        return TechniqueHit(
            id=str(item["id"]),
            name=str(item.get("name", item["id"])),
            category=str(item.get("category", "")),
            summary=str(item.get("summary", "")),
            hardware=hardware,
            projects=list(dict.fromkeys([*primary, *_project_names(item.get("projects"))])),
            source="api",
            body=body,
        )

    def _http_get(self, path: str, params: dict[str, Any] | None = None) -> httpx.Response:
        url = f"{self.api_base}{path}"
        if self._http_client is not None:
            return self._http_client.get(url, params=params, timeout=self.timeout)
        with httpx.Client(timeout=self.timeout) as client:
            return client.get(url, params=params)

    def _search_api(
        self,
        query: str,
        hardware: str | None,
        category: str | None,
        limit: int,
        exclude_ids: frozenset[str],
        exclude_projects: frozenset[str],
    ) -> list[TechniqueHit]:
        # The API cannot filter server-side: over-fetch, then filter client-side before the limit.
        fetch = min(200, limit * 4 + len(exclude_ids)) if exclude_ids or exclude_projects else limit
        params: dict[str, Any] = {"limit": fetch}
        if query:
            params["q"] = query
        if hardware:
            params["hardware"] = hardware
        if category:
            params["category"] = category

        resp = self._http_get("/techniques", params=params)
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("items", []) if isinstance(payload, dict) else []
        if exclude_projects and any("project" not in it and "projects" not in it for it in items):
            raise RuntimeError(
                "lxe API response omits project metadata; cannot enforce exclude_projects "
                "(use a local lxe checkout for clean retrieval)"
            )
        hits = (self._api_item_to_hit(item, include_body=False) for item in items)
        return [h for h in hits if not _excluded(h, exclude_ids, exclude_projects)][:limit]

    def _get_api(self, technique_id: str) -> TechniqueHit | None:
        resp = self._http_get(f"/techniques/{quote(technique_id, safe='')}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or "id" not in payload:
            return None
        return self._api_item_to_hit(payload, include_body=True)
