#!/usr/bin/env bash
# Pokreće komandu unutar sparc64 okruženja; repozitorijum je montiran na /work i to je radni folder.
#
#   sudo bash zadatak_b/scripts/in_sparc.sh python3 -c "import sys; print(sys.byteorder)"
#   sudo bash zadatak_b/scripts/in_sparc.sh python3 -m pytest -x -p no:cacheprovider zadatak_b/tests
set -euo pipefail

CHROOT=${CHROOT:-/srv/sparc64}
REPO=$(cd "$(dirname "$0")/../.." && pwd)

[[ $EUID -eq 0 ]] || { echo "Pokreni sa sudo." >&2; exit 1; }
[[ -x "$CHROOT/usr/bin/python3" ]] || { echo "Nema $CHROOT; prvo: sudo bash zadatak_b/scripts/setup_sparc_chroot.sh" >&2; exit 1; }
[[ $# -gt 0 ]] || { echo "Upotreba: $0 <komanda> [argumenti]" >&2; exit 1; }

mkdir -p "$CHROOT/work" "$CHROOT/proc" "$CHROOT/sys" "$CHROOT/dev"
cleanup() {
    # rezultati koje je napisao root vraćaju se vlasniku repozitorijuma
    chown -R "$(stat -c %u:%g "$REPO")" "$REPO/zadatak_b/results" 2>/dev/null || true
    for m in work dev sys proc; do umount "$CHROOT/$m" 2>/dev/null || umount -l "$CHROOT/$m" 2>/dev/null || true; done
}
trap cleanup EXIT

mountpoint -q "$CHROOT/work" || mount --bind "$REPO" "$CHROOT/work"
mountpoint -q "$CHROOT/proc" || mount -t proc proc "$CHROOT/proc"
mountpoint -q "$CHROOT/sys"  || mount --bind /sys "$CHROOT/sys"
mountpoint -q "$CHROOT/dev"  || mount --bind /dev "$CHROOT/dev"
mkdir -p "$REPO/zadatak_b/results"

chroot "$CHROOT" /usr/bin/env PYTHONDONTWRITEBYTECODE=1 /bin/sh -c 'cd /work && exec "$@"' sh "$@"
