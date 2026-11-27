#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "${1:-$root/rom}"
mkdir -p ptmp
fsck.erofs --extract=ptmp --no-preserve product_a.img > product.log 2>&1
mkdir -p apk
cp -- ptmp/priv-app/MiuiCamera/MiuiCamera.apk apk/
ls -la -- apk
printf 'Retained product_a.img, product.log and ptmp.\n'
