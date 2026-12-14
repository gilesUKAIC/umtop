#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Build umtop as a single native binary with Nuitka.
#
#   ./build.sh                 -> ./umtop
#   sudo install -m755 umtop /usr/local/bin/umtop
#
# Needs a C compiler, patchelf and the Python headers, e.g.
#   Fedora:        sudo dnf install gcc patchelf python3-devel python3-pip
#   Debian/Ubuntu: sudo apt install build-essential patchelf python3-dev python3-pip
set -eu

cd "$(dirname "$0")"

# only "not installed" is handled here; any other problem (missing Python.h,
# patchelf, compiler) is reported by Nuitka itself below
if ! python3 -c "import nuitka" >/dev/null 2>&1; then
    echo "Nuitka not found. Install it with:  python3 -m pip install --user nuitka" >&2
    python3 -m pip --version >/dev/null 2>&1 ||
        echo "(pip is missing too: sudo dnf install python3-pip  /  sudo apt install python3-pip)" >&2
    exit 1
fi

python3 -m nuitka \
    --onefile \
    --output-filename=umtop \
    --remove-output \
    umtop.py

echo
echo "Built ./umtop"
echo "Install:  sudo install -m755 umtop /usr/local/bin/umtop"
