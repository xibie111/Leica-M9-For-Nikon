#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "${1:-$root/rom}"
mkdir -p system
fsck.erofs --extract=system --no-preserve system_a.img > system.log 2>&1
printf 'Extracted system; retained system_a.img and system.log.\n'
