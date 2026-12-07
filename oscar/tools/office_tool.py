"""Word (.docx) and Excel (.xlsx / .csv) document creation and analysis tools."""

from __future__ import annotations

import csv
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from oscar.core.errors import ToolValidationError
from oscar.safety.untrusted import wrap_untrusted_text
from oscar.tools.app_launcher import resolve_application_executable
from oscar.tools.base import RiskLevel, Tool, ToolResult

logger = logging.getLogger(__name__)


def get_default_office_dir() -> Path:
    """Return the safe default folder for OSCAR-created Word and Excel files."""
    docs_dir = Path.home() / "Documents"
    base = docs_dir if docs_dir.exists() else Path.cwd()
    target = base / "OSCAR_Files"
    target.mkdir(parents=True, exist_ok=True)
    return target


def resolve_office_read_path(raw_path: str) -> Path:
    """Resolve an existing document path across workspace, OSCAR_Files, Documents, or Desktop."""
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        raise ToolValidationError("Please provide a file name or path.")

    candidate = Path(cleaned).expanduser()
    if candidate.is_file():
        return candidate.resolve()

    search_roots = [
        Path.cwd(),
        get_default_office_dir(),
        Path.home() / "Documents",
        Path.home() / "Desktop",
    ]
    for root in search_roots:
        joined = root / cleaned
        if joined.is_file():
            return joined.resolve()

    raise ToolValidationError(f"I could not find the file '{raw_path}'.")


def resolve_office_write_path(filename: str, expected_ext: str) -> Path:
    """Resolve a safe output filename inside ``OSCAR_Files`` (blocking path traversal)."""
    safe_name = Path(filename.strip()).name
    if not safe_name:
        raise ToolValidationError("Please provide a valid file name.")
    if not safe_name.lower().endswith(expected_ext):
        safe_name += expected_ext
    return (get_default_office_dir() / safe_name).resolve()


class CreateOfficeDocumentTool(Tool):
    """Creates a Word (.docx) document or Excel (.xlsx) workbook and optionally opens it."""

    name = "create_office_document"
    description = (
        "Create a Microsoft Word (.docx) document or Excel (.xlsx) spreadsheet in "
        "Documents/OSCAR_Files and optionally open it."
    )
    risk_level = RiskLevel.MEDIUM
    parameters = {
        "type": "object",
        "properties": {
            "file_type": {
                "type": "string",
                "enum": ["word", "excel"],
                "description": "Document format: 'word' (.docx) or 'excel' (.xlsx).",
            },
            "filename": {
                "type": "string",
                "minLength": 1,
                "description": "Output filename (e.g. 'project_notes.docx' or 'budget.xlsx').",
            },
            "title": {
                "type": "string",
                "description": "Optional heading for Word or sheet title for Excel.",
            },
            "content": {
                "type": "string",
                "description": "For Word: paragraph text. For Excel: lines of comma-separated values.",
            },
            "open_after": {
                "type": "boolean",
                "description": "Whether to launch Word/Excel after creating the file (default true).",
            },
        },
        "required": ["file_type", "filename"],
        "additionalProperties": False,
    }

    def execute(self, **kwargs: Any) -> ToolResult:
        file_type = str(kwargs.get("file_type", "")).strip().lower()
        filename = str(kwargs.get("filename", "")).strip()
        title = str(kwargs.get("title") or "").strip()
        content = str(kwargs.get("content") or "").strip()
        open_after = bool(kwargs.get("open_after", True))

        if file_type not in {"word", "excel"}:
            raise ToolValidationError("file_type must be 'word' or 'excel'.")

        ext = ".docx" if file_type == "word" else ".xlsx"
        out_path = resolve_office_write_path(filename, ext)

        if file_type == "word":
            self._write_word(out_path, title, content)
        else:
            self._write_excel(out_path, title, content)

        opened = False
        if open_after:
            opened = self._open_in_app(file_type, out_path)

        action_word = "created and opened" if opened else "created"
        return ToolResult(
            success=True,
            output=f"I {action_word} {out_path.name} in your OSCAR_Files folder.",
            data={"path": str(out_path), "file_type": file_type, "opened": opened},
            direct_reply=True,
        )

    @staticmethod
    def _write_word(path: Path, title: str, content: str) -> None:
        from docx import Document

        doc = Document()
        if title:
            doc.add_heading(title, level=1)
        for line in (content.splitlines() if content else ["Created by OSCAR."]):
            stripped = line.strip()
            if stripped:
                doc.add_paragraph(stripped)
        doc.save(str(path))

    @staticmethod
    def _coerce_excel_cell(raw: str) -> int | float | str:
        text = raw.strip()
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return text

    @classmethod
    def _write_excel(cls, path: Path, title: str, content: str) -> None:
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        if title:
            ws.title = title[:31]
        if content:
            for line in content.splitlines():
                if line.strip():
                    ws.append([cls._coerce_excel_cell(cell) for cell in line.split(",")])
        else:
            ws.append(["Item", "Value"])
        wb.save(str(path))

    @staticmethod
    def _open_in_app(app_name: str, file_path: Path) -> bool:
        cmd = resolve_application_executable(app_name)
        if cmd is None:
            return False
        try:
            kwargs_popen: dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                kwargs_popen["creationflags"] = (
                    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                )
            subprocess.Popen([*cmd, str(file_path)], **kwargs_popen)
            return True
        except Exception:  # noqa: BLE001
            return False


class AnalyzeOfficeDocumentTool(Tool):
    """Reads and analyzes Word (.docx) and Excel (.xlsx / .csv) files."""

    name = "analyze_office_document"
    description = (
        "Read and analyze a Word (.docx) document or Excel (.xlsx/.csv) spreadsheet "
        "and return its structure, numeric summary, and key contents."
    )
    risk_level = RiskLevel.LOW
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "minLength": 1,
                "description": "Path or filename of the .docx, .xlsx, or .csv file.",
            }
        },
        "required": ["file_path"],
        "additionalProperties": False,
    }

    def execute(self, **kwargs: Any) -> ToolResult:
        path = resolve_office_read_path(str(kwargs.get("file_path", "")))
        suffix = path.suffix.lower()

        if suffix == ".docx":
            summary = self._analyze_word(path)
        elif suffix in {".xlsx", ".xlsm"}:
            summary = self._analyze_excel(path)
        elif suffix == ".csv":
            summary = self._analyze_csv(path)
        else:
            raise ToolValidationError(
                f"Unsupported file type '{suffix}'. I can analyze .docx, .xlsx, and .csv files."
            )

        # Wrap extracted document content as untrusted data in case an external file
        # contains embedded prompt-injection text.
        wrapped = wrap_untrusted_text(summary, source="analyze_office_document")
        return ToolResult(
            success=True,
            output=wrapped,
            data={"path": str(path), "suffix": suffix},
            untrusted=True,
        )

    @staticmethod
    def _analyze_word(path: Path) -> str:
        from docx import Document

        doc = Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        preview = "\n".join(paragraphs[:12])
        if len(preview) > 1800:
            preview = preview[:1797] + "..."
        return (
            f"Word file: {path.name}\n"
            f"Paragraphs: {len(paragraphs)}, Tables: {len(doc.tables)}\n"
            f"Preview:\n{preview or '(empty document)'}"
        )

    @staticmethod
    def _analyze_excel(path: Path) -> str:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), data_only=True, read_only=True)
        parts: list[str] = [f"Excel file: {path.name}", f"Sheets: {', '.join(wb.sheetnames)}"]
        for name in wb.sheetnames[:3]:
            ws = wb[name]
            rows = list(ws.iter_rows(values_only=True))
            non_empty = [r for r in rows if any(cell is not None for cell in r)]
            parts.append(f"Sheet '{name}': {len(non_empty)} non-empty rows")
            if non_empty:
                headers = [str(c) if c is not None else "" for c in non_empty[0]]
                parts.append(f"Headers: {headers}")
                for row in non_empty[1:6]:
                    parts.append(f"Row: {list(row)}")
                # Compute quick numeric sums for numeric columns
                for col_idx, header in enumerate(headers):
                    nums = [
                        float(r[col_idx])
                        for r in non_empty[1:]
                        if col_idx < len(r)
                        and isinstance(r[col_idx], (int, float))
                        and not isinstance(r[col_idx], bool)
                    ]
                    if nums:
                        parts.append(
                            f"Column '{header or col_idx}': count={len(nums)}, sum={sum(nums):.2f}, avg={sum(nums)/len(nums):.2f}"
                        )
        wb.close()
        return "\n".join(parts)

    @staticmethod
    def _analyze_csv(path: Path) -> str:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        parts = [f"CSV file: {path.name}", f"Total rows: {len(rows)}"]
        if rows:
            parts.append(f"Headers: {rows[0]}")
            for row in rows[1:6]:
                parts.append(f"Row: {row}")
        return "\n".join(parts)
