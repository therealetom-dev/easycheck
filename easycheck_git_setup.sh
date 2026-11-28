#!/usr/bin/env bash
set -Eeuo pipefail

REPO_URL='https://github.com/therealetom-dev/easycheck.git'
PROJECT_DIR="${1:-$HOME/Documents/_EasyCheck}"

fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || fail 'Git is not installed or not on PATH.'
[[ -d "$PROJECT_DIR" ]] || fail "Project directory not found: $PROJECT_DIR"
cd "$PROJECT_DIR"

# Refuse to initialise the wrong directory by checking for the project entry points.
[[ -f server.py && -f vision.py && -f ocr.py ]] || fail 'This does not look like the EasyCheck project root (expected server.py, vision.py and ocr.py).'

if [[ ! -d .git ]]; then
  git init
fi

# Keep an existing origin intact unless it already points at this repository.
if git remote get-url origin >/dev/null 2>&1; then
  CURRENT_ORIGIN="$(git remote get-url origin)"
  case "$CURRENT_ORIGIN" in
    "$REPO_URL"|"https://github.com/therealetom-dev/easycheck"|"git@github.com:therealetom-dev/easycheck.git"|"git@github.com:therealetom-dev/easycheck") ;;
    *) fail "An origin remote already exists and points elsewhere: $CURRENT_ORIGIN. Nothing was changed to it." ;;
  esac
else
  git remote add origin "$REPO_URL"
fi

# Add safe defaults without replacing an existing .gitignore.
GITIGNORE='.gitignore'
touch "$GITIGNORE"
add_ignore() {
  local entry="$1"
  grep -Fqx -- "$entry" "$GITIGNORE" || printf '%s\n' "$entry" >> "$GITIGNORE"
}
if ! grep -Fq '# EasyCheck / local environment' "$GITIGNORE"; then
  printf '\n# EasyCheck / local environment\n' >> "$GITIGNORE"
fi
for entry in \
  '.venv/' 'venv/' '__pycache__/' '*.py[cod]' '.pytest_cache/' \
  '.env' '.env.*' '!.env.example' '*.log' '.DS_Store' \
  '.idea/' '.vscode/' 'tmp/' 'temp/' 'backups/' '*.tar.gz'; do
  add_ignore "$entry"
done

# Use main for the first/default project branch.
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  git branch -M main
else
  CURRENT_BRANCH="$(git branch --show-current)"
  [[ "$CURRENT_BRANCH" == 'main' ]] || printf 'Keeping existing branch: %s\n' "$CURRENT_BRANCH"
fi

# Stage the project and let the user inspect exactly what will be committed.
git add -A
if git diff --cached --quiet; then
  printf '\nNo new changes to commit.\n'
else
  printf '\nFiles staged for the initial/update commit:\n'
  git diff --cached --stat
  printf '\nReview the staged file list (especially for credentials or private data):\n'
  git diff --cached --name-only
  printf '\n'
  read -r -p 'Commit these files and push to GitHub? [y/N] ' CONFIRM
  [[ "$CONFIRM" =~ ^[Yy]$ ]] || { printf 'Cancelled. Staged files remain staged; nothing was committed or pushed.\n'; exit 0; }
  git commit -m 'Set up EasyCheck project'
fi

BRANCH="$(git branch --show-current)"
[[ -n "$BRANCH" ]] || fail 'Could not determine the current branch.'
printf '\nPushing branch %s to %s ...\n' "$BRANCH" "$REPO_URL"
# Fetch first so a non-empty/unrelated GitHub history is detected before pushing.
git fetch origin "$BRANCH" >/dev/null 2>&1 || true
if git show-ref --verify --quiet "refs/remotes/origin/$BRANCH"; then
  if ! git merge-base HEAD "refs/remotes/origin/$BRANCH" >/dev/null 2>&1; then
    fail "GitHub already has a separate history on '$BRANCH'. No force-push was attempted. Reconcile the histories before pushing."
  fi
fi
git push -u origin "$BRANCH"
printf '\nGit setup complete.\n'
git remote -v
printf '\nFuture updates:\n  git add -A\n  git commit -m "Describe your change"\n  git push\n'
