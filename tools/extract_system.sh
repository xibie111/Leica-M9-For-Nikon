#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "${1:-$root/rom}"
mkdir -p system
fsck.erofs --extract=system --no-preserve system_a.img > system.log 2>&1
test -f system/system/bin/linker64
mkdir -p "$root/emu/root"
ln -sfn -- "$PWD/system/system" "$root/emu/root/system"
ls -- "$root/emu/root/system/bin/linker64"
readlink -f -- "$root/emu/root/system/bin/linker64"
printf 'Retained system_a.img and system.log.\n'
