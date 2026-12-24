#!/usr/bin/env python3
"""Copy the shared-library closure of ELF files into an AppDir usr/lib folder.

Libraries on the AppImage excludelist (glibc, libstdc++, X11, Wayland, GL/DRM,
fontconfig, ...) are intentionally left to the host so they match its drivers.
"""
import os
import re
import shutil
import subprocess
import sys

EXCLUDE = {
    "ld-linux.so.2", "ld-linux-x86-64.so.2", "libanl.so.1", "libasound.so.2",
    "libBrokenLocale.so.1", "libcidn.so.1", "libcom_err.so.2", "libc.so.6",
    "libdl.so.2", "libdrm.so.2", "libEGL.so.1", "libexpat.so.1",
    "libfontconfig.so.1", "libfreetype.so.6", "libfribidi.so.0", "libgbm.so.1",
    "libgcc_s.so.1", "libglapi.so.0", "libGLdispatch.so.0", "libGL.so.1",
    "libGLX.so.0", "libgmp.so.10", "libgpg-error.so.0", "libharfbuzz.so.0",
    "libICE.so.6", "libjack.so.0", "libm.so.6", "libmvec.so.1",
    "libnss_compat.so.2", "libnss_dns.so.2", "libnss_files.so.2",
    "libnss_hesiod.so.2", "libnss_nisplus.so.2", "libnss_nis.so.2",
    "libOpenGL.so.0", "libpipewire-0.3.so.0", "libpthread.so.0",
    "libresolv.so.2", "librt.so.1", "libSM.so.6", "libstdc++.so.6",
    "libthread_db.so.1", "libusb-1.0.so.0", "libutil.so.1", "libuuid.so.1",
    "libwayland-client.so.0", "libX11.so.6", "libX11-xcb.so.1",
    "libxcb-dri2.so.0", "libxcb-dri3.so.0", "libxcb.so.1", "libz.so.1",
    "libvulkan.so.1",
}


def excluded(name):
    return name in EXCLUDE or name.startswith(("libcuda.so", "libnvidia-", "libnss_"))


def ldd_deps(path):
    result = subprocess.run(["ldd", path], capture_output=True, text=True)
    deps = []
    for line in result.stdout.splitlines():
        line = line.strip()
        match = re.match(r"(\S+)\s+=>\s+(\S+)", line)
        if match:
            name, target = match.group(1), match.group(2)
            if target == "not found":
                print(f"warning: missing dependency {name} for {path}", file=sys.stderr)
            elif target.startswith("/") and os.path.exists(target):
                deps.append((name, os.path.realpath(target)))
            continue
        match = re.match(r"(/\S+)\s+\(", line)
        if match and os.path.exists(match.group(1)):
            deps.append((os.path.basename(match.group(1)), os.path.realpath(match.group(1))))
    return deps


def iter_files(roots):
    for root in roots:
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                path = os.path.join(root, name)
                if os.path.isfile(path):
                    yield path
        elif os.path.exists(root):
            yield root
        else:
            print(f"warning: scan root missing: {root}", file=sys.stderr)


def main():
    if len(sys.argv) < 3:
        print("usage: collect-libs.py <dest-lib-dir> <file-or-dir>...", file=sys.stderr)
        return 2
    dest = sys.argv[1]
    os.makedirs(dest, exist_ok=True)
    copies = {}  # realpath -> installed basename
    links = {}   # link name reported by ldd -> installed basename
    for path in iter_files(sys.argv[2:]):
        try:
            with open(path, "rb") as handle:
                if handle.read(4) != b"\x7fELF":
                    continue
        except OSError:
            continue
        for name, real in ldd_deps(path):
            if excluded(name) or excluded(os.path.basename(real)):
                continue
            base = os.path.basename(real)
            copies[real] = base
            links[name] = base
    for real, base in sorted(copies.items()):
        target = os.path.join(dest, base)
        if not os.path.exists(target):
            shutil.copy2(real, target)
        os.chmod(target, 0o755)
    symlinks = 0
    for link, base in sorted(links.items()):
        if link == base or excluded(link):
            continue
        target = os.path.join(dest, link)
        if os.path.lexists(target):
            if os.path.realpath(target) == os.path.join(dest, base):
                continue
            os.remove(target)
        os.symlink(base, target)
        symlinks += 1
    unique = sorted(set(copies.values()))
    total = sum(os.path.getsize(os.path.join(dest, base)) for base in unique)
    print(f"collected {len(unique)} libraries ({total / 1048576:.1f} MiB, {symlinks} symlinks) into {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
