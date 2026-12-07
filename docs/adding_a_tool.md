# Adding a New Tool to OSCAR

OSCAR's `ToolRegistry` (`oscar/tools/registry.py`) automatically discovers every concrete subclass of `Tool` placed inside `oscar/tools/`. Adding a new capability requires creating **one Python file** and (recommended) one unit test.

## Step 1: Create a New File in `oscar/tools/`

Create `oscar/tools/system_status_tool.py`:

```python
"""Example tool reporting CPU and memory usage on the local machine."""

from __future__ import annotations

import platform
from typing import Any

from oscar.tools.base import RiskLevel, Tool, ToolResult


class SystemInfoTool(Tool):
    """Returns basic operating system and Python runtime details."""

    name = "get_system_info"
    description = "Report the host operating system and architecture."
    risk_level = RiskLevel.LOW
    parameters = {
        "type": "object",
        "properties": {
            "include_python": {
                "type": "boolean",
                "description": "Whether to mention the Python version.",
            }
        },
        "additionalProperties": False,
    }

    def execute(self, **kwargs: Any) -> ToolResult:
        include_python = bool(kwargs.get("include_python", False))
        os_name = platform.system()
        if include_python:
            py_ver = platform.python_version()
            text = f"OSCAR is running on {os_name} with Python {py_ver}."
        else:
            text = f"OSCAR is running on {os_name}."
        return ToolResult(success=True, output=text, data={"os": os_name})
```

### Rules for Tool Classes
1. **No required `__init__` arguments**: `ToolRegistry.discover()` instantiates `YourTool()` with no arguments.
2. **Choose the right `RiskLevel`**:
   - `RiskLevel.LOW`: Read-only queries (time, weather, timers, search). Runs immediately.
   - `RiskLevel.MEDIUM`: Reversible real-world or simulated state changes (lights, fans, reminders). Requires spoken yes/no confirmation unless whitelisted in `safety.trusted_medium_tools`.
   - `RiskLevel.HIGH`: Destructive or sensitive actions (file deletion, shell commands, payments). Disabled by default (`safety.allow_high_risk: false`) and always requires confirmation if enabled.
3. **Define strict JSON Schema `parameters`**: Set `"additionalProperties": False` and list `"required"` fields so invalid LLM arguments are caught by `ToolRegistry.validate_arguments()` before `execute()` runs.
4. **Mark external data as untrusted**: If your tool fetches text from the internet, emails, or external files, wrap the text with `wrap_untrusted_text(text, source=self.name)` and return `ToolResult(..., untrusted=True)`.

## Step 2: Verify Auto-Discovery

Run Python or `pytest` to verify your tool is discovered automatically:

```bash
python -c "from oscar.tools.registry import ToolRegistry; r = ToolRegistry(); print(r.discover())"
```

You should see `'get_system_info'` in the printed list without editing `registry.py` or `agent.py`.

## Step 3: Add a Unit Test

Add a test in `tests/test_tools.py` verifying discovery, argument validation, and `execute()` output, then run:

```bash
pytest -v
```
