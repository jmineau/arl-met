# arl-met development tasks. CI runs these same recipes.

set positional-arguments

# Show available recipes
list:
    @just --list

# Install the project and dev tools into .venv
sync:
    uv sync

# Update uv.lock after changing dependencies
lock:
    uv lock

# Lint and check formatting (no changes)
lint:
    uv run ruff check
    uv run ruff format --check

# Fix lint and format the code
format:
    uv run ruff check --fix
    uv run ruff format

# Type check with pyrefly
type-check:
    uv run pyrefly check

# Require docstrings on the public API
docstr:
    uv run docstr-coverage src/arlmet --skip-magic --skip-init --skip-property --fail-under 95

# Run the tests in parallel (up to 8 workers, idle ones steal queued tests so a few slow tests do not pile up on one worker; `-n 0` for serial), skipping network and slow ones
test *args:
    uv run pytest -n auto --maxprocesses=8 --dist worksteal -m "not network and not slow" "$@"

# Run the tests that need live network access (NOAA's S3 archives)
test-network *args:
    uv run pytest -m network "$@"

# Install every dependency, the dev tools too, at the minimum pyproject.toml declares (the CI floors job; run `just test` next). EXTRAS: the extras to include; `just sync-floors ""` for none
sync-floors extras="--all-extras":
    #!/usr/bin/env bash
    set -euo pipefail
    uv venv --clear
    floors="$(mktemp)"
    uv pip compile pyproject.toml --group dev $1 --resolution lowest-direct --quiet -o "$floors"
    uv pip install --requirement "$floors"
    uv pip install --no-deps --editable .
    rm -f "$floors"

# Run the tests with coverage (coverage.xml, junit.xml for Codecov) and list the 25 slowest
cov *args:
    just test --cov --durations=25 --cov-report=term --cov-report=xml --junitxml=junit.xml -o junit_family=legacy "$@"

# Build the HTML docs, running every example, failing on warnings
build-docs:
    rm -rf docs/_build docs/reference/api
    uv run sphinx-build -M html docs docs/_build -W --keep-going

# Serve the docs at http://127.0.0.1:PORT, rebuilding on every save (Ctrl-C stops)
docs-serve port="8000":
    uv run sphinx-autobuild docs docs/_build/html --port "$1" --watch src --re-ignore 'reference/api/' --re-ignore '_build/' --re-ignore '__pycache__/'

# Everything the Code Quality workflow checks, plus the tests
quality-check: lint type-check docstr test

# Run every pre-commit hook on every file
pre-commit:
    uv run pre-commit run --all-files

# Build the sdist and this platform's wheel into dist/ and check them (CI uses cibuildwheel)
dist:
    rm -rf dist
    uv build
    uv run twine check --strict dist/*

# At release, draft the CHANGELOG entries from the commits since the last release
changelog:
    @uv run git-cliff --unreleased --strip all

# Print the version setuptools-scm computes from git
version:
    @uv run python -m setuptools_scm

# Tag and push release VERSION (e.g. `just release 0.2.0`); CI publishes it
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    v="$1"
    test -z "$(git status --porcelain)" || { echo "Working tree is not clean." >&2; exit 1; }
    test "$(git branch --show-current)" = main || { echo "Release from main." >&2; exit 1; }
    git fetch --quiet --tags origin main
    test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" || { echo "main is not in sync with origin/main." >&2; exit 1; }
    grep -q "^## \[$v\]" CHANGELOG.md || { echo "CHANGELOG.md has no '## [$v]' section." >&2; exit 1; }
    # PEP 440: the version must be in normal form and newer than every v* tag,
    # or installers would not see it as the latest release.
    uv run --no-sync python - "$v" <<'PY'
    import subprocess
    import sys

    from packaging.version import InvalidVersion, Version

    new = Version(sys.argv[1])
    if str(new) != sys.argv[1]:
        sys.exit(f"{sys.argv[1]} normalizes to {new}; release it as {new}.")
    tags = subprocess.run(["git", "tag", "--list", "v*"], capture_output=True, text=True, check=True).stdout.split()
    old = []
    for tag in tags:
        try:
            old.append(Version(tag[1:]))
        except InvalidVersion:
            pass
    if old and new <= max(old):
        sys.exit(f"{new} is not newer than the latest release, v{max(old)}.")
    PY
    git tag --annotate "v$v" --message "arl-met $v"
    git push origin "v$v"
    echo "Pushed v$v; the Publish workflow builds and releases it."

# Remove build artifacts and caches
clean:
    rm -rf build dist src/*.egg-info .pytest_cache .ruff_cache .pyrefly_cache
    rm -rf .coverage coverage.xml junit.xml htmlcov docs/_build docs/reference/api
    find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
