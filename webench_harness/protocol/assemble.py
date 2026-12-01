"""Assemble a solver prompt from the shared blocks.

Usage: python3 assemble.py examples/<name>.fields.json
Writes examples/<name>.prompt.txt. Fails on any missing or unresolved field.
Limits come from settings.json, never from the fields file.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOKEN = re.compile(r"\{\{([A-Z_]+)\}\}")
CATEGORIES = ["construct", "read", "diagnose", "verify", "repair",
              "edit", "compress", "convert", "merge", "adapt"]


def assemble(fields_path):
    fields = json.loads(Path(fields_path).read_text())
    settings = json.loads((ROOT / "settings.json").read_text())
    fields.update({
        "TOTAL_REPLIES": settings["total_replies"],
        "TOOL_MINUTES": settings["tool_minutes"],
        "CPU_THREADS": settings["cpu_threads"],
        "RAM_GB": settings["ram_gb"],
    })
    condition, category = fields["CONDITION"], fields["CATEGORY"]
    if condition not in ("MAIN", "OPEN"):
        raise ValueError("CONDITION must be MAIN or OPEN")
    if category not in CATEGORIES:
        raise ValueError("Unknown CATEGORY: " + category)
    task_block = "P3_" + category
    if category == "verify" and fields.get("VERIFY_KIND") == "claims":
        task_block = "P3_verify_claims"  # v5.6: claims about behaviour on stated data, not universal properties
    blocks = ["P0_preamble", "P1_header", "P2_condition_" + condition,
              task_block, "P4_actions", "P5_final"]

    def fill(match):
        name = match.group(1)
        if name not in fields:
            raise ValueError("Missing field: " + name)
        return str(fields[name])

    parts = []
    for block in blocks:
        text = (ROOT / "prompts" / (block + ".txt")).read_text()
        parts.append(TOKEN.sub(fill, text).rstrip())
    prompt = "\n\n".join(parts) + "\n"
    if "{{" in prompt or "}}" in prompt:
        raise ValueError("Unresolved field in assembled prompt")
    return prompt


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve()
    suffix = ".fields.json"
    if not source.name.endswith(suffix):
        sys.exit("Input file name must end with " + suffix)
    target = source.with_name(source.name[:-len(suffix)] + ".prompt.txt")
    if target == source:
        sys.exit("Refusing to overwrite the input file")
    target.write_text(assemble(source))
    print(target)
