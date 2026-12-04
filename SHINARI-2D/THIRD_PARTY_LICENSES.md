# Third-party licenses

SHINARI-2D's own code, documentation, samples, and media are released under the [MIT License](LICENSE), unless a file states otherwise.
The source release and Portable ZIP do not contain a Python environment or third-party
binary packages. Setup installs packages from the Python Package Index (PyPI) on the
user's machine. Their own license terms and installed notices apply.

Two source files of the optional GPU worker re-implement the arithmetic of SciPy functions by following the library source. They are listed, with the copyright notice and license text of SciPy, under [Source code adapted from third-party projects](#source-code-adapted-from-third-party-projects).

The list below summarizes the main packages reviewed on 2026-08-26 for Windows and
CPython 3.14. See `requirements.txt` for pinned CPU package versions. Pip selects
indirect dependencies at installation time, so check the installed package notices for
the exact versions and terms on your computer.

## CPU environment

| Package | License or notice | Role |
|---|---|---|
| CPython | Python Software Foundation License | supported Python interpreter |
| NumPy and SciPy | BSD-3-Clause, with additional notices for bundled components | numerical computation |
| opencv-python | Apache-2.0 for OpenCV, with additional notices in the installed wheel | correlation and image processing |
| PySide6, Shiboken6, and Qt | LGPL-3.0-only, GPL options, or commercial terms; SHINARI-2D dynamically loads the unmodified libraries under LGPL-3.0-only | GUI and in-app report submission |
| Matplotlib | Matplotlib license; installed fonts have separate notices | plotting and export |
| tifffile | BSD-3-Clause | multi-page TIFF input and output |
| imagecodecs | BSD-3-Clause for imagecodecs; bundled codecs have separate notices | TIFF and image codecs |
| psutil | BSD-3-Clause | hardware detection |
| threadpoolctl | BSD-3-Clause | limit native numerical threads in batch worker processes; version 3.6.0 installed notice checked on 2026-10-13 |
| muDIC *(optional)* | MIT; its installed dependencies have their own terms | global DIC backend listed in `requirements-mudic.txt` |

## Optional isolated NVIDIA GPU environment

On a PC where setup detects an NVIDIA GPU, it installs a separate environment. Its package list
is in `src/gpu_worker/requirements-gpu.lock`. CuPy is MIT-licensed, cuda-pathfinder is
Apache-2.0-licensed, and NVIDIA's binary packages carry proprietary terms. The NVIDIA
packages include their own license files and are subject to the
[NVIDIA Software License Agreement and CUDA terms](https://docs.nvidia.com/cuda/eula/index.html).
No GPU binaries are bundled with SHINARI-2D.

## Redistribution notes

Setup downloads these dependencies; the source release and Portable ZIP do not redistribute
their binaries. If you make an offline installer or other package that includes third-party
binaries, consult their installed license files and include the applicable notices.
For Qt, see the [official Qt for Python licensing page](https://doc.qt.io/qtforpython-6/licenses.html).

## Source code adapted from third-party projects

The optional GPU worker reproduces the image interpolation of the CPU analysis, which calls SciPy. Two of its source files therefore re-implement the arithmetic of the library functions listed below, following the library source operation by operation. Both files are part of the source release and the Portable ZIP.

| SHINARI-2D code | Library source it follows | License of the library |
|---|---|---|
| `remap_emulation.py` (`bspline3_prefilter`, `bspline3_sample`, `bspline5_prefilter`, `bspline5_sample`) and the `bspline3` and `bspline5` CUDA prefilter and samplers in `icgn_backend.py` | SciPy 1.17.0 `scipy/ndimage/src/ni_splines.c` and `scipy/ndimage/src/ni_interpolation.c` | BSD-3-Clause |

The copyright notice and license text below were copied without change from the SciPy repository at the stated tag on 2026-10-08.

### SciPy

SciPy is distributed under the BSD 3-Clause License. The texts are from its repository
(https://github.com/scipy/scipy) at tag v1.17.0. `scipy/ndimage/src/ni_splines.c` has no
notice of its own at that tag.

`LICENSE.txt`:

```text
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Header of `scipy/ndimage/src/ni_interpolation.c`:

```text
/* Copyright (C) 2003-2005 Peter J. Verveer
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above
 *    copyright notice, this list of conditions and the following
 *    disclaimer in the documentation and/or other materials provided
 *    with the distribution.
 *
 * 3. The name of the author may not be used to endorse or promote
 *    products derived from this software without specific prior
 *    written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS
 * OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
 * GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
```
