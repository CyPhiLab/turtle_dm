"""
Label contact sheets with Claude Code in headless mode (`claude -p`).

Each sheet gets one fresh, non-interactive Claude Code call with the same
prompt (config/species_prompt.md, filled in with config/species_list.csv), the
Read tool only, and a JSON schema that restricts every label to the allowed
codes.  Calls use whatever account the `claude` CLI is logged in with, so a
Claude subscription works and no API key is needed; usage counts against the
plan's limits.

The script is resumable: sheets that already have a valid label file are
skipped, so it can be re-run after hitting a usage limit or a job time limit.

Outputs, under --work:
    labels/sheet_0001.json ...   {"sheet", "labels": [{"cell","code","confidence"}], ...}
    labels/failed/               raw output of calls that never validated
    labels/run_info.json         model, CLI version, prompt hash (for the methods section)

Usage:
    python -m src.species.label_with_claude --work species_work/gp4 --dry-run
    python -m src.species.label_with_claude --work species_work/gp4 --jobs 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

CONFIG = Path(__file__).parent.parent.parent / "config"
EXTRA_CODES = ["unknown_fish", "off_target", "not_fish"]
CONFIDENCE = ["high", "medium", "low"]


def load_species(path: Path = CONFIG / "species_list.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_prompt(sheet_rel: str, n_cells: int, species: pd.DataFrame,
                 template_path: Path = CONFIG / "species_prompt.md") -> str:
    table = "\n".join(
        f"- `{r.code}`: {r.common_name}" +
        ("" if r.scientific_name == r.family else f" ({r.scientific_name})")
        for r in species.itertuples()
    )
    return template_path.read_text().format(
        sheet_path=sheet_rel, n_cells=n_cells, species_table=table)


def build_schema(codes: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "labels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "cell": {"type": "integer"},
                        "code": {"type": "string", "enum": codes},
                        "confidence": {"type": "string", "enum": CONFIDENCE},
                    },
                    "required": ["cell", "code", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["labels"],
        "additionalProperties": False,
    }


def _extract_labels(stdout: str):
    """
    Pull the labels list out of `claude -p --output-format json` output.

    Returns (labels, model_ids), where model_ids are the exact models that
    served the call (from the output's modelUsage field).
    """
    outer = json.loads(stdout)
    models = sorted(outer.get("modelUsage", {}))
    if outer.get("is_error"):
        raise ValueError(f"claude reported an error: {outer.get('result')!r:.300}")
    for key in ("structured_output", "structuredOutput"):
        if isinstance(outer.get(key), dict):
            return outer[key]["labels"], models
    text = outer.get("result", "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1:
        raise ValueError("no JSON object in result")
    return json.loads(text[start:end + 1])["labels"], models


def _validate(labels, n_cells: int, codes: set[str]) -> None:
    cells = sorted(int(l["cell"]) for l in labels)
    if cells != list(range(1, n_cells + 1)):
        raise ValueError(f"expected cells 1..{n_cells}, got {cells}")
    bad = [l["code"] for l in labels if l["code"] not in codes]
    if bad:
        raise ValueError(f"codes not in species list: {bad}")
    if any(l["confidence"] not in CONFIDENCE for l in labels):
        raise ValueError("bad confidence value")


def label_sheet(sheet: str, n_cells: int, work: Path, species: pd.DataFrame,
                codes: list[str], model: str, retries: int, timeout: int) -> str:
    out = work / "labels" / f"{sheet}.json"
    prompt = build_prompt(f"sheets/{sheet}.png", n_cells, species)
    cmd = ["claude", "-p", prompt,
           "--model", model,
           "--tools", "Read", "--allowedTools", "Read",
           "--output-format", "json",
           "--json-schema", json.dumps(build_schema(codes)),
           "--strict-mcp-config",  # load no MCP servers: faster, fewer moving parts
           "--no-session-persistence"]
    last_err, stdout = None, ""
    for attempt in range(1, retries + 2):
        try:
            proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True,
                                  timeout=timeout)
            stdout = proc.stdout
            if proc.returncode != 0:
                raise RuntimeError(f"exit {proc.returncode}: {proc.stderr.strip()[:300]}")
            labels, models = _extract_labels(stdout)
            _validate(labels, n_cells, set(codes))
            out.write_text(json.dumps({"sheet": sheet, "model": model,
                                       "models_used": models,
                                       "labels": sorted(labels, key=lambda l: l["cell"])},
                                      indent=1))
            (work / "labels" / "failed" / f"{sheet}.txt").unlink(missing_ok=True)
            return f"{sheet}: ok"
        except Exception as e:  # noqa: BLE001 - every failure is retried, then logged
            last_err = e
            time.sleep(5 * attempt)
    (work / "labels" / "failed" / f"{sheet}.txt").write_text(f"{last_err}\n\n{stdout}")
    return f"{sheet}: FAILED ({last_err})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--model", default="opus",
                   help="Model alias or ID passed to `claude --model`.")
    p.add_argument("--jobs", type=int, default=1,
                   help="Parallel calls. Keep low on a subscription; limits are per account.")
    p.add_argument("--limit", type=int, default=None,
                   help="Label at most this many sheets (e.g. for a pilot run).")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--timeout", type=int, default=600, help="Seconds per call.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the prompt for the first sheet and exit.")
    a = p.parse_args()

    work = a.work.resolve()
    index = pd.read_csv(work / "sheets" / "index.csv")
    species = load_species()
    codes = species["code"].tolist() + EXTRA_CODES
    (work / "labels" / "failed").mkdir(parents=True, exist_ok=True)

    sizes = index.groupby("sheet")["cell"].max()
    todo = [s for s in sizes.index
            if not (work / "labels" / f"{s}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]

    if a.dry_run:
        s = todo[0] if todo else sizes.index[0]
        print(build_prompt(f"sheets/{s}.png", int(sizes[s]), species))
        print(f"\n{len(todo)} of {len(sizes)} sheets still to label.")
        return

    prompt_hash = hashlib.sha256(
        build_prompt("sheets/X.png", 16, species).encode()).hexdigest()[:12]
    version = subprocess.run(["claude", "--version"], capture_output=True,
                             text=True).stdout.strip()
    (work / "labels" / "run_info.json").write_text(json.dumps(
        {"model": a.model, "claude_cli": version, "prompt_sha256_12": prompt_hash,
         "species_codes": codes}, indent=1))

    print(f"Labelling {len(todo)} sheets with model={a.model}, jobs={a.jobs}")
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = [pool.submit(label_sheet, s, int(sizes[s]), work, species, codes,
                            a.model, a.retries, a.timeout) for s in todo]
        for f in as_completed(futs):
            print(f.result(), flush=True)

    failed = list((work / "labels" / "failed").glob("*.txt"))
    if failed:
        print(f"{len(failed)} sheets failed; see labels/failed/. Re-run to retry them.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
