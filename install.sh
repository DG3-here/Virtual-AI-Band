#!/usr/bin/env bash
# Virtual AI Band: one-command installer and launcher (macOS and Linux).
#   curl -fsSL https://raw.githubusercontent.com/DG3-here/Virtual-AI-Band/main/install.sh | bash
# Run it again any time: it updates the app and starts it. Options (pass after "bash -s --"): --no-run
set -euo pipefail

REPO="https://github.com/DG3-here/Virtual-AI-Band.git"
DIR="${VAB_DIR:-$HOME/Virtual-AI-Band}"
RUN=1
for a in "$@"; do [ "$a" = "--no-run" ] && RUN=0; done

say()  { printf "\n\033[1;35m==>\033[0m \033[1m%s\033[0m\n" "$*"; }
fail() { printf "\n\033[1;31mError:\033[0m %s\n" "$*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || fail "git is missing. On a Mac run: xcode-select --install   then run this command again."

say "1/4  Getting the app into $DIR"
if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull --ff-only -q || echo "(could not update, using the copy you have)"
else
  git clone -q "$REPO" "$DIR"
fi
cd "$DIR"

say "2/4  Preparing Python 3.12"
PY="$DIR/.venv/bin/python"
if [ ! -x "$PY" ]; then
  if command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv .venv
  else
    if ! command -v uv >/dev/null 2>&1; then
      echo "Python 3.12 not found, installing the small 'uv' helper to fetch it..."
      curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || fail "could not install uv. Install Python 3.12 from python.org and run this command again."
      export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
    uv venv --python 3.12 .venv -q
  fi
fi

say "3/4  Installing libraries (first time only, takes a minute or two)"
STAMP=".venv/.installed-$(shasum requirements.txt | cut -c1-12)"
if [ ! -f "$STAMP" ]; then
  grep -v -i "scikit" requirements.txt > .venv/requirements.run.txt   # scikit-learn is only for training your own gesture model
  if command -v uv >/dev/null 2>&1 && ! "$PY" -m pip --version >/dev/null 2>&1; then
    uv pip install -q --python "$PY" -r .venv/requirements.run.txt
  else
    "$PY" -m pip install -q --disable-pip-version-check -r .venv/requirements.run.txt
  fi
  touch "$STAMP"
fi

say "4/4  Ready"
if [ "$RUN" -eq 1 ]; then
  echo "Starting Virtual AI Band. Allow camera access if asked. Press Q in the window to quit."
  echo "Next time, run the same command again, or:  cd $DIR && .venv/bin/python main.py"
  exec "$PY" main.py
else
  echo "Installed. Start it with:  cd $DIR && .venv/bin/python main.py"
fi
