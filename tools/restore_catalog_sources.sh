#!/usr/bin/env bash
# Materialize the two Python source trees used for the offline catalog replay.
# Inputs: extracted source-only handoff, new directory, private Forgejo base URL.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: bash $0 HANDOFF NEW_DIRECTORY FORGEJO_URL" >&2
    exit 2
fi
handoff=$(realpath "$1")
mkdir -- "$2" # Refuse to change an existing checkout.
cd -- "$2"
forge=${3%/}
recipes="$handoff/recipes/recipes-2f55dfb2cc1eada7af2bf8d9f93bab62977eb658-from-5917b8f0e6df1cbd9860141d11a05e9de6bfc1a0.bundle"
runtime="$handoff/runtime/runtime-aef9a430.bundle"
printf '%s  %s\n' bd02bbf5a59e1f29aa71778f4d6ff5560be1d9e53a860542f35dec85f869b133 "$recipes" \
    21a576f469e41ded615ad76a5b53d3b73e9ce1487dbe2f9bd360ff9210cc6c4c "$runtime" | sha256sum -c -

restore() (
    git init -q "$1"
    cd "$1"
    git fetch --no-tags --no-recurse-submodules "$forge/stromboli/$2.git" "${@:5}"
    git bundle verify "$3"
    git fetch --no-tags --no-recurse-submodules "$3" "$4"
    git -c submodule.recurse=false checkout -q --detach FETCH_HEAD
)
restore runtime up-hyperflare-inference "$runtime" refs/heads/runtime \
    refs/heads/port/upstream-746-998:refs/replay/runtime-base
[[ $(git -C runtime rev-parse HEAD) == aef9a43090e9ebd3f18f03abcfae2d2d186d783a ]]
restore recipes up-hyperflare-recipes "$recipes" refs/private/export/recipes \
    refs/heads/feat/dp-ep-split-grammar-998:refs/replay/recipe-base \
    refs/pull/24/head:refs/replay/24 refs/pull/25/head:refs/replay/25
cd recipes
[[ $(git rev-parse HEAD) == 2f55dfb2cc1eada7af2bf8d9f93bab62977eb658 ]]

# The builder commits are local. Synthesize commit objects for the verified
# trees; do not identify those objects as the builder's commits.
export GIT_AUTHOR_NAME='Catalog replay' GIT_AUTHOR_EMAIL=replay@invalid
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
export GIT_AUTHOR_DATE='2000-01-01T00:00:00Z' GIT_COMMITTER_DATE='2000-01-01T00:00:00Z'
w13=$(git merge-tree --write-tree --merge-base 4c2cb9e5e321a90e8c85eb8e3d415329c5dfd432 HEAD 193404ed8d3c428bdda5e027f20f671f3dcecabf)
[[ $w13 == b1e000ef500a3fa4aac4c8c0b05e57e84837de4d ]]
parent=$(git commit-tree "$w13" -p HEAD -p 193404ed8d3c428bdda5e027f20f671f3dcecabf -m 'Reconstructed wide recipe tree')
subset=$(git merge-tree --write-tree --merge-base 5917b8f0e6df1cbd9860141d11a05e9de6bfc1a0 "$parent" 95a730206c137a07c50e99dd2a3e4f552b75732b)
[[ $subset == 0dc5b22c4c615e1102334fc59047bcba009c34c6 ]]
git -c submodule.recurse=false checkout -q --detach "$(git commit-tree "$subset" -p "$parent" -m 'Reconstructed narrow recipe tree')"
printf 'Runtime commit: %s\nRecipes tree: %s\n' "$(git -C ../runtime rev-parse HEAD)" "$subset"
