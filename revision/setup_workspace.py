"""Create the working folders that the revision scripts expect.

Usage: python revision/setup_workspace.py <workspace folder>

The workspace gets two folders. `repo/` holds the 40 predictor analysis and every additional check.
`repo21/` holds the integrated comparison restricted to the 21 comparable predictors.
Survey files are not included; copy them as described in revision/README.md."""
import shutil, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = Path(sys.argv[1]).resolve()
SHARED = ('comparators.py', 'design.py', 'match_yrbss.py', 'inclusive_tune.py', 'inclusive_eval.py')


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f'{OUT} is not empty')
    for name in ('repo', 'repo21'):
        w = OUT / name
        for d in ('analysis', 'metadata', 'build'):
            shutil.copytree(ROOT / d, w / d, ignore=shutil.ignore_patterns('__pycache__'))
        for d in ('results', 'data/yrbss_raw', 'Raw data'):
            (w / d).mkdir(parents=True)
    for f in SRC.glob('*.py'):
        if f.name not in ('setup_workspace.py', 'common_matched_codes.py', 'evaluate_21predictors.py'):
            shutil.copy2(f, OUT / 'repo' / f.name)
    w = OUT / 'repo21'
    for f in SHARED:
        shutil.copy2(SRC / f, w / f)
    shutil.copy2(SRC / 'common_matched_codes.py', w / 'common.py')
    shutil.copy2(SRC / 'evaluate_21predictors.py', w / 'evaluate.py')
    shutil.copy2(ROOT / 'metadata/kyrbs2020_2024_21predictor_list.csv', w / 'metadata/kyrbs2020_2024_40predictor_list.csv')
    print('created', OUT / 'repo', 'and', OUT / 'repo21')


if __name__ == '__main__':
    main()
