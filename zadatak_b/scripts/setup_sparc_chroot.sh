#!/usr/bin/env bash
# Pravi Debian sparc64 okruženje (chroot) na Fedori i u njega instalira python3-onnxruntime.
#
# Kako radi: qemu-user-static + binfmt omogućavaju Linuxu da pokrene SPARC64 programe tako što ih
# QEMU u letu prevodi u x86 instrukcije. debootstrap skida minimalni Debian za sparc64 iz
# debian-ports arhive. Sve što se kasnije pokrene u tom folderu (python3, onnxruntime) je pravi
# SPARC64 big-endian kod, emuliran.
#
# Pokreće se JEDNOM, kao root:
#   sudo bash zadatak_b/scripts/setup_sparc_chroot.sh
# Promjenljive (opciono): CHROOT=/srv/sparc64  MIRROR=http://ftp.ports.debian.org/debian-ports/
set -euo pipefail

CHROOT=${CHROOT:-/srv/sparc64}
MIRROR=${MIRROR:-http://ftp.ports.debian.org/debian-ports/}
KEY_POOL=https://deb.debian.org/debian/pool/main/d/debian-ports-archive-keyring/

[[ $EUID -eq 0 ]] || { echo "Pokreni sa sudo." >&2; exit 1; }
[[ $(uname -m) == x86_64 ]] || echo "Upozorenje: očekivan x86_64 host, a ovo je $(uname -m)." >&2
if [[ -e "$CHROOT/usr/bin/python3" ]]; then
    echo "$CHROOT već postoji i ima python3; preskačem debootstrap (obriši ga ručno za novu instalaciju)."
fi

echo "== 1/5 Paketi na Fedori (QEMU user mode, debootstrap, alati za raspakivanje .deb) =="
dnf install -y qemu-user-static debootstrap binutils zstd xz curl gnupg2
systemctl restart systemd-binfmt
if ! ls /proc/sys/fs/binfmt_misc/ | grep -q sparc64; then
    echo "binfmt za sparc64 nije registrovan; provjeri: ls /proc/sys/fs/binfmt_misc/" >&2
    exit 1
fi

echo "== 2/5 Ključ kojim su potpisani debian-ports paketi =="
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
DEB=$(curl -fsSL "$KEY_POOL" | grep -o 'debian-ports-archive-keyring_[^"]*_all\.deb' | sort -uV | tail -1)
[[ -n "$DEB" ]] || { echo "Ne mogu da nađem keyring paket na $KEY_POOL" >&2; exit 1; }
curl -fsSL -o "$WORK/keyring.deb" "$KEY_POOL$DEB"
(cd "$WORK" && ar x keyring.deb && tar -xf data.tar.*)
KEYRING=$(find "$WORK/usr/share/keyrings" \( -name 'debian-ports-archive-keyring.gpg' -o -name 'debian-ports-archive-keyring.pgp' \) | head -1)
[[ -n "$KEYRING" ]] || { echo "Keyring fajl nije nađen u $DEB" >&2; exit 1; }
echo "keyring: $DEB"

if [[ ! -e "$CHROOT/usr/bin/python3" ]]; then
    echo "== 3/5 Minimalni Debian sparc64 (prva faza na hostu, druga faza emulirano; traje) =="
    mkdir -p "$CHROOT"
    debootstrap --arch=sparc64 --foreign --variant=minbase --keyring="$KEYRING" unstable "$CHROOT" "$MIRROR"
    cp /usr/bin/qemu-sparc64-static "$CHROOT/usr/bin/" 2>/dev/null || true
    chroot "$CHROOT" /debootstrap/debootstrap --second-stage
fi

echo "== 4/5 Izvori paketa i instalacija python3-onnxruntime =="
cat > "$CHROOT/etc/apt/sources.list" <<EOF
deb $MIRROR unstable main
deb $MIRROR unreleased main
EOF
cp "$KEYRING" "$CHROOT/etc/apt/trusted.gpg.d/debian-ports-archive-keyring.gpg"
cp /etc/resolv.conf "$CHROOT/etc/resolv.conf"
chroot "$CHROOT" apt-get update
chroot "$CHROOT" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 python3-numpy python3-onnxruntime python3-onnx python3-pytest util-linux

echo "== 5/5 Provjera: mora ispisati 'sparc64 big' i verziju onnxruntime =="
chroot "$CHROOT" python3 -c "import platform, sys, numpy, onnxruntime as ort; print(platform.machine(), sys.byteorder, 'numpy', numpy.__version__, 'onnxruntime', ort.__version__, ort.get_available_providers())"
echo "Gotovo. Komande unutar okruženja: sudo bash zadatak_b/scripts/in_sparc.sh <komanda>"
