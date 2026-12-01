#!/usr/bin/env bash
# Build (or reuse) the shared `gen_ai` env for the whole training, from the
# repo's single root requirements.txt. Python 3.12, no sudo: uses the native
# python3.12 if present, otherwise falls back to a user-space `uv` install.
#
# Usage:
#   ./setup_gen_ai_env.sh [-r requirements.txt] [-e ~/gen_ai] [-f]
#
#   -r  Path to requirements.txt (default: $HOME/requirements.txt, falling
#       back to requirements.txt in the repo root next to this script)
#   -e  Path to the venv to create/reuse (default: $HOME/gen_ai)
#   -f  Force rebuild even if the venv already exists

set -euo pipefail

REQUIREMENTS=""
VENV_DIR="$HOME/gen_ai"
FORCE=0

while getopts ":r:e:f" opt; do
  case "$opt" in
    r) REQUIREMENTS="$OPTARG" ;;
    e) VENV_DIR="$OPTARG" ;;
    f) FORCE=1 ;;
    *) echo "Usage: $0 [-r requirements.txt] [-e venv_dir] [-f]" >&2; exit 1 ;;
  esac
done

if [ -z "$REQUIREMENTS" ]; then
  if [ -f "$HOME/requirements.txt" ]; then
    REQUIREMENTS="$HOME/requirements.txt"
  else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REQUIREMENTS="$SCRIPT_DIR/../requirements.txt"
  fi
fi

if [ ! -f "$REQUIREMENTS" ]; then
  echo "requirements.txt introuvable : $REQUIREMENTS" >&2
  exit 1
fi
REQUIREMENTS="$(cd "$(dirname "$REQUIREMENTS")" && pwd)/$(basename "$REQUIREMENTS")"

echo "== requirements.txt : $REQUIREMENTS"
echo "== venv cible       : $VENV_DIR"

# S'assure que le venv a bien un pip fonctionnel, quelle que soit la
# distro. Certaines (Debian/Ubuntu notamment) livrent un `python3.12 -m venv`
# sans pip embarqué et désactivent même `ensurepip` -> on retombe alors sur
# get-pip.py, exécuté avec le python du venv (aucun sudo, rien touché au
# système).
ensure_pip() {
  if [ -x "$VENV_DIR/bin/pip" ]; then
    return
  fi
  echo "== pip absent du venv : tentative via ensurepip"
  # Ne pas se fier au seul code de sortie : certains builds (ex. python
  # standalone installé par uv) rendent 0 sans pour autant créer bin/pip.
  "$VENV_DIR/bin/python" -m ensurepip --upgrade >/tmp/gen_ai_ensurepip.log 2>&1 || true
  if [ -x "$VENV_DIR/bin/pip" ]; then
    return
  fi
  echo "== ensurepip n'a pas produit de pip fonctionnel (log: /tmp/gen_ai_ensurepip.log) : bootstrap via get-pip.py"
  curl -LsS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip-gen_ai.py
  "$VENV_DIR/bin/python" /tmp/get-pip-gen_ai.py
  rm -f /tmp/get-pip-gen_ai.py
  if [ ! -x "$VENV_DIR/bin/pip" ]; then
    echo "ERREUR: impossible d'obtenir un pip fonctionnel dans $VENV_DIR" >&2
    exit 1
  fi
}

# Réutiliser l'env existant si valide et qu'on ne force pas
if [ "$FORCE" -eq 0 ] && [ -x "$VENV_DIR/bin/python" ]; then
  echo "== $VENV_DIR existe déjà : $("$VENV_DIR/bin/python" --version)"
  echo "== -f pour forcer une reconstruction, sinon on passe direct à l'install/refresh des dépendances."
  ensure_pip
else
  rm -rf "$VENV_DIR"

  if command -v python3.12 >/dev/null 2>&1; then
    echo "== python3.12 natif trouvé : $(command -v python3.12)"
    python3.12 -m venv "$VENV_DIR"
  else
    echo "== pas de python3.12 natif : installation sans sudo via uv"
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    uv python install 3.12
    uv venv --python 3.12 "$VENV_DIR"
  fi

  ensure_pip
  "$VENV_DIR/bin/pip" install -U pip wheel
fi

echo "== Installation des dépendances depuis $REQUIREMENTS"
"$VENV_DIR/bin/pip" install -r "$REQUIREMENTS"

echo "== Enregistrement du kernel Jupyter 'gen_ai'"
"$VENV_DIR/bin/python" -m ipykernel install --user --name gen_ai --display-name "gen_ai"

echo "== Contrôle rapide des imports"
"$VENV_DIR/bin/python" -c "import langchain, langgraph, langsmith, chromadb, faiss, pytest; print('imports OK')"

echo "== gen_ai prêt : $VENV_DIR ($("$VENV_DIR/bin/python" --version))"
