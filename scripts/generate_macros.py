#!/usr/bin/env python3
import shutil
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_latex_macros import generate_latex_file


def main():
    artifacts = REPO_ROOT / 'artifacts'
    if not artifacts.exists():
        print("No artifacts directory found")
        return 1

    json_files = list(artifacts.glob('**/*.json'))
    results_json = artifacts / 'results.json'
    if not results_json.exists():
        print(f'No {results_json} found — run the notebook first (just run).', file=sys.stderr)
        return 1

    warning_tex = artifacts / 'synthetic-data-warning.tex'
    macros_out = artifacts / 'artifacts-macros.tex'
    generate_latex_file([str(results_json)], str(macros_out))

    paper_artifacts = REPO_ROOT / 'paper' / 'artifacts'
    paper_artifacts.mkdir(parents=True, exist_ok=True)
    shutil.copy2(results_json, paper_artifacts / 'results.json')
    generate_latex_file([str(results_json)], str(paper_artifacts / 'artifacts-macros.tex'))
    if warning_tex.exists():
        shutil.copy2(warning_tex, paper_artifacts / 'synthetic-data-warning.tex')

    for jf in json_files:
        if jf == results_json:
            continue
        generate_latex_file([str(jf)], str(jf.with_suffix('.tex')))

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
