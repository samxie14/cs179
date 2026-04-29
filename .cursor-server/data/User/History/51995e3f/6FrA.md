# Running the CS149 reference binaries on `titan` without sudo

The course ships pre-built reference binaries (`cudaScan_ref_x86` in `asst3-master/scan/` and `render_ref_x86` in `asst3-master/render/`). They were built on a newer Linux distro than `titan`'s Ubuntu 22.04, so they fail to run out of the box. This document records every layer of mismatch encountered and how to fix each one without root access.

## Errors hit, in order

1. `version 'GLIBCXX_3.4.32' not found` — system libstdc++ is too old.
2. `version 'GLIBC_2.38' not found` — system glibc is too old.
3. `code=222, the provided PTX was compiled with an unsupported toolchain` — embedded PTX (ISA 8.7 / CUDA 12.7) is newer than the installed driver supports.
4. `code=803, system has unsupported display driver / cuda driver combination` — CUDA forward-compatibility shim refuses to bind on a non-data-center GPU (RTX A5000).
5. `libglut.so.3.12: cannot open shared object file` — render binary needs FreeGLUT 3.12; system has 3.9.
6. `libGL.so.1: undefined symbol: _glapi_tls_Current` — pulling in NVIDIA's full driver tree dragged in NVIDIA's libGL, which conflicts with system Mesa.

## Strategy

1. Wrap each binary in a shell script that invokes a newer dynamic linker explicitly with `--library-path` pointing at locally-extracted libraries. This sidesteps the system loader entirely without modifying anything global.
2. **Don't replace `libcuda.so`.** Forward compatibility is gated to data-center GPUs and refuses the RTX A5000. Instead, keep the system's `libcuda.so` (driver 555) and replace **only the JIT compiler plugin** `libnvidia-ptxjitcompiler.so.1` with one from a newer driver — that single library decides whether a given PTX ISA version is accepted.
3. Render binary uses libGL/libglut at link time but never calls into them when running with `-f file` output. Override only the genuinely-missing `libglut.so.3.12`; let the system supply libGL.

## Step-by-step

All commands assume `cd ~/lab4/asst3-master/libs` unless otherwise noted. Create that directory first.

### 1. Extract a newer glibc and libstdc++ from Ubuntu 24.04 `.deb` packages

```bash
mkdir -p ~/lab4/asst3-master/libs && cd ~/lab4/asst3-master/libs

# glibc 2.39
wget http://archive.ubuntu.com/ubuntu/pool/main/g/glibc/libc6_2.39-0ubuntu8_amd64.deb
dpkg-deb -x libc6_*.deb .

# libstdc++6 from gcc-14 (URL 404s on bumps; check
# https://packages.ubuntu.com/noble/amd64/libstdc++6/download for current rev)
wget http://security.ubuntu.com/ubuntu/pool/main/g/gcc-14/libstdc++6_14.2.0-4ubuntu2~24.04.1_amd64.deb
dpkg-deb -x libstdc++6_*.deb .
```

After extraction, `usr/lib/x86_64-linux-gnu/` contains `libc.so.6`, `libstdc++.so.6`, and the matching dynamic linker `ld-linux-x86-64.so.2`.

### 2. Extract just the PTX JIT compiler from a newer NVIDIA driver

The driver `.run` installer contains userspace components that can be unpacked without installing.

```bash
cd ~/lab4/asst3-master/libs
wget https://us.download.nvidia.com/XFree86/Linux-x86_64/570.124.04/NVIDIA-Linux-x86_64-570.124.04.run
sh NVIDIA-Linux-x86_64-570.124.04.run --extract-only

# Keep ONLY the JIT compiler — pulling in the rest of the tree drags in
# NVIDIA's libGL which conflicts with system Mesa (error 6 above).
mkdir -p jit-only
cp -P NVIDIA-Linux-x86_64-570.124.04/libnvidia-ptxjitcompiler.so.570.124.04 jit-only/
ln -sf libnvidia-ptxjitcompiler.so.570.124.04 jit-only/libnvidia-ptxjitcompiler.so.1
```

This is the key insight: the kernel-mode driver (555) stays in charge of the GPU. The userspace JIT plugin (570) just translates PTX 8.7 → SASS, which the older kernel module then runs.

### 3. (Render binary only) Extract `libglut.so.3.12`

```bash
cd ~/lab4/asst3-master/libs
wget http://archive.ubuntu.com/ubuntu/pool/universe/f/freeglut/libglut3.12_3.4.0-1build1_amd64.deb
dpkg-deb -x libglut3.12_*.deb .

# Move libglut into a render-only directory so it doesn't pollute the scan
# binary's library search path.
mkdir -p render-extras
mv usr/lib/x86_64-linux-gnu/libglut.so.3.12* render-extras/
```

If the URL 404s (Ubuntu rolls package versions over time), look up the current one at https://packages.ubuntu.com/noble/amd64/libglut3.12/download.

### 4. Wrapper for the scan binary

Rename the real binary aside and write a wrapper with the same name:

```bash
cd ~/lab4/asst3-master/scan
mv cudaScan_ref_x86 cudaScan_ref_x86_real
```

Create `cudaScan_ref_x86`:

```bash
#!/bin/bash
NEWLIBS=~/lab4/asst3-master/libs/usr/lib/x86_64-linux-gnu
JIT=~/lab4/asst3-master/libs/jit-only
exec $NEWLIBS/ld-linux-x86-64.so.2 \
  --library-path $JIT:$NEWLIBS:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64 \
  $(dirname "$0")/cudaScan_ref_x86_real "$@"
```

`chmod +x cudaScan_ref_x86`.

### 5. Wrapper for the render binary

```bash
cd ~/lab4/asst3-master/render
mv render_ref_x86 render_ref_x86.real
chmod +x render_ref_x86.real
```

Create `render_ref_x86`:

```bash
#!/bin/bash
NEWLIBS=~/lab4/asst3-master/libs/usr/lib/x86_64-linux-gnu
JIT=~/lab4/asst3-master/libs/jit-only
EXTRAS=~/lab4/asst3-master/libs/render-extras
DIR=$(dirname "$0")
exec $NEWLIBS/ld-linux-x86-64.so.2 \
  --library-path $JIT:$NEWLIBS:$EXTRAS:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64 \
  $DIR/render_ref_x86.real "$@"
```

`chmod +x render_ref_x86`.

## How the search path is ordered (and why)

`--library-path` is consulted in left-to-right order, so position matters:

1. **`$JIT`** — first, so the new `libnvidia-ptxjitcompiler.so.1` is found before the system driver's older copy. Crucially, this directory contains *only* the JIT plugin; if it contained NVIDIA's `libGL.so.1` we'd reintroduce error 6.
2. **`$NEWLIBS`** — supplies the noble glibc + libstdc++.
3. **`$EXTRAS`** (render only) — supplies `libglut.so.3.12`.
4. **`/usr/lib/x86_64-linux-gnu`** — system fallback for everything else, including `libcuda.so.1` (driver 555) which we deliberately keep.
5. **`/usr/local/cuda/lib64`** — `libcudart.so.12`.

The wrapper invokes the noble-version `ld-linux-x86-64.so.2` directly rather than relying on the binary's hardcoded interpreter (which points at the system loader); this is required because the noble glibc and the noble loader are tightly coupled and only work together.

## Verification

```bash
# scan
cd ~/lab4/asst3-master/scan
./cudaScan_ref_x86 -m scan -i random -n 1000000

# render
cd ~/lab4/asst3-master/render
mkdir -p logs
./render_ref_x86 -r cuda -b 0:1 rgb -s 1024 -f logs/refsanity
```

Both should print "Found 2 CUDA devices" and a positive `Total:` time. The graders (`python3 checker.py` in either directory) will then invoke the wrappers transparently because the wrapper script has the same filename as the original binary.

## Things that did NOT work

- **CUDA Forward Compatibility (`cuda-compat-12-7`)** — drops in a userspace `libcuda.so.1` from a newer driver. Refuses to bind on RTX A5000 (officially data-center GPUs only) → error 803.
- **Replacing the entire system libGL stack with noble's libglvnd + Mesa** — internal version mismatch between `libGL.so.1` (libglvnd 1.7) and the locally-extracted `libglapi.so.0` (Mesa 24.x dropped the `_glapi_tls_Current` symbol that the older libGL still wants). Solution: don't replace libGL at all — the binary references zero GL symbols on the file-output path.
- **Pointing `--library-path` at the full extracted NVIDIA driver directory** — drags in NVIDIA's `libGL.so.1` which then can't find `_glapi_tls_Current` from the system `libglapi`. Hence the `jit-only` directory with strictly the one library we need.