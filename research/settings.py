"""Paths and settings for the research scripts and tests, read from YAML files.

    research/config.yaml           shared: `paths:` (every path is built from these few folders) and `system:`
    research/<folder>/config.yaml  one per folder (data_prep, models, pose, verify), one section per script
    tests/config.yaml              paths for the app checks
    research/config.local.yaml     your machine's paths (not in git; copy config.local.example.yaml)
    $FALL_CONFIG                   one more YAML file, if this environment variable is set
The last two override the others key by key; a section may appear in only one of the others.

Strings may use ${name} for another entry of `paths:` or an environment variable, and ${name:-fallback}.

In a script:
    import settings as S
    C = S.args("train_videomae")      # that script's section (argparse defaults, constants)
    S.path("models")                  # a folder from `paths:`, as a Path
    S.cfg["system"]["checker_threshold"]

In a Slurm job (after `REPO=...`):   eval "$(python3 "$REPO/research/settings.py" --shell)"
exports REPO, WORK, MODELS, LORA, GROUP, ... (every entry of `paths:`, upper case).
"""
import os
import sys
from pathlib import Path

import yaml

RESEARCH = Path(__file__).resolve().parent
REPO = RESEARCH.parent


def FOLDER_FILES():
    """The per-folder settings files: research/<folder>/config.yaml and tests/config.yaml."""
    return sorted(RESEARCH.glob("*/config.yaml")) + [f for f in [REPO / "tests" / "config.yaml"] if f.is_file()]


def _merge(a, b):
    for k, v in (b or {}).items():
        a[k] = _merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def _expand(s, lookup):
    """Replace ${name} and ${name:-fallback} (nested allowed)."""
    out, i = [], 0
    while True:
        j = s.find("${", i)
        if j < 0:
            return "".join(out) + s[i:]
        depth, k = 1, j + 2
        while depth:
            if k >= len(s):
                raise ValueError(f"unclosed ${{ in {s!r}")
            if s.startswith("${", k):
                depth, k = depth + 1, k + 2
            else:
                depth, k = depth - (s[k] == "}"), k + 1
        inner = s[j + 2:k - 1]
        name, _, fallback = inner.partition(":-")
        val = lookup(name)
        if val in (None, ""):
            if ":-" not in inner:
                raise KeyError(f"${{{name}}} is not set: add it to paths: in research/config.local.yaml or export it")
            val = _expand(fallback, lookup)
        out += [s[i:j], val]
        i = k


def _load():
    cfg, owner = {}, {}
    for f in [RESEARCH / "config.yaml", *FOLDER_FILES()]:  # each section may be defined in one file only
        for k, v in (yaml.safe_load(open(f)) or {}).items():
            if k in owner:
                raise ValueError(f"section {k!r} is in both {owner[k]} and {f}")
            owner[k], cfg[k] = f, v
    for f in (RESEARCH / "config.local.yaml", os.environ.get("FALL_CONFIG")):  # overrides, key by key
        if f and Path(f).is_file():
            cfg = _merge(cfg, yaml.safe_load(open(f)) or {})
    raw = {"repo": str(REPO), "research": str(RESEARCH), "app": str(REPO / "app"), **cfg.get("paths", {})}
    done, busy = {}, set()

    def lookup(name):
        if name in done:
            return done[name]
        if name in raw:
            if name in busy:
                raise ValueError(f"paths: {name} refers to itself")
            busy.add(name)
            done[name] = os.path.expanduser(_expand(str(raw[name]), lookup))
            busy.discard(name)
            return done[name]
        return os.environ.get(name)

    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return os.path.expanduser(_expand(v, lookup)) if isinstance(v, str) and "${" in v else v

    cfg["paths"] = {k: lookup(k) for k in raw}
    return {k: (v if k == "paths" else walk(v)) for k, v in cfg.items()}


cfg = _load()


def path(name):
    return Path(cfg["paths"][name])


def args(name):
    """The settings section of one script (by file name without .py)."""
    return cfg.get(name, {})


def add_code_paths():
    """Make every research folder with Python files, and app/, importable (modules are found by name)."""
    dirs = [REPO / "app"] + sorted({p.parent for p in RESEARCH.rglob("*.py") if "__pycache__" not in p.parts})
    sys.path[:0] = [str(d) for d in dirs if str(d) not in sys.path]


if __name__ == "__main__":
    if sys.argv[1:] == ["--shell"]:
        import shlex
        for k, v in cfg["paths"].items():
            print(f"export {k.upper()}={shlex.quote(v)}")
    elif sys.argv[1:2] == ["get"]:
        v = cfg
        for k in sys.argv[2].split("."):
            v = v[k]
        print(v)
    else:
        print(yaml.safe_dump(cfg, sort_keys=False))
