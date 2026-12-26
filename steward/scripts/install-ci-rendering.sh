#!/usr/bin/env bash
# Install Mesa from Ubuntu's signed archives without querying unrelated runner feeds.
set -euo pipefail

ubuntu=/etc/apt/sources.list.d/ubuntu.sources
if [[ ! -s "$ubuntu" ]]; then
  ubuntu=/etc/apt/sources.list
fi
if [[ ! -s "$ubuntu" ]]; then
  echo "Ubuntu package sources are missing on this runner" >&2
  exit 1
fi

sources=(-o "Dir::Etc::sourcelist=$ubuntu" -o Dir::Etc::sourceparts=-)
sudo apt-get "${sources[@]}" update
sudo apt-get "${sources[@]}" install -y --no-install-recommends \
  libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri
