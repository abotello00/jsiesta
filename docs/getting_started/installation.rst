Installation
============

jsiesta is a Python package (``jax_siesta``, with the ``jsiesta`` command) plus a compiled C++ library,
``libjsiesta_ffi``, that holds the mesh, integral and exchange-correlation kernels. There are three ways to get
both: ``pip install`` from a checkout (builds the library into the installed package), the development set-up
(editable install, library in ``cpp/build``), and either of them with the GPU kernels.

Not provided: no package on PyPI or conda-forge, no prebuilt wheels and no container image. Every installation
compiles the library on the machine where it will run.

Requirements
------------

.. list-table::
   :widths: 25 75

   * - Python
     - 3.11 or newer (tested with 3.12)
   * - C++ compiler and CMake
     - C++17 (GCC or Clang), CMake 3.20 or newer. ``pip`` fetches CMake and Ninja from PyPI when they are missing
       or too old.
   * - Libxc
     - Versions 5.1 to 7.x (tested with 6.2.2, 7.0.0 and 7.1.2); needed for meta-GGA and hybrid functionals and
       used for all functionals when present. **Required by default**: the build stops with a message when it
       does not find Libxc (see below for the opt-out).
   * - `uv <https://docs.astral.sh/uv/>`_
     - Used by ``make venv`` for the development set-up (plain ``pip`` works too)
   * - Optional
     - CUDA 12 and a CUDA ``jaxlib`` for the GPU build; the extras ``ase``, ``netcdf`` (``.nc`` files),
       ``hdf5`` (``.downfold.h5``), ``dispersion`` (DFT-D3), ``plot`` (matplotlib), ``bobyqa``

Route 1: ``pip install`` from a checkout
----------------------------------------

.. code-block:: bash

   git clone https://github.com/abotello00/jsiesta.git
   python3.12 -m venv jsiesta-env && source jsiesta-env/bin/activate

   LIBXC_ROOT=/path/to/libxc pip install ./jsiesta            # or ./jsiesta[ase], ./jsiesta[ase,netcdf,plot]
   jsiesta --info                                              # shows the library that was built and loaded

The build backend is `scikit-build-core <https://scikit-build-core.readthedocs.io>`_: it runs CMake on ``cpp/``
in a temporary directory and installs ``libjsiesta_ffi.so`` into ``jax_siesta/_lib`` of the installed package,
next to a build record (``jsiesta_ffi_build.json``: build type, compiler, Libxc version and location, the jaxlib
whose header was used). It takes 15 to 20 s on a laptop (8 threads, ``CMAKE_BUILD_PARALLEL_LEVEL=4``), plus the
download of the build requirements the first time. ``pip install <sdist>.tar.gz`` works the same way; the sdist
contains ``pyproject.toml``, ``README.md``, ``cpp/`` and ``jax_siesta/`` only.

The newest jax that pip resolves is used at run time (the test suite runs with jax 0.12.1 on Python 3.12, the versions of
``requirements-dev.txt``; jax 0.12.1 needs Python 3.12 and scipy 1.15. Until 2026-12-16 the suite ran with jax
0.4.38 on Python 3.11, which remains the oldest supported jax). To get the tested versions, add ``-c requirements-dev.txt`` to the ``pip install`` command.

**Libxc discovery.** In this order: ``LIBXC_ROOT`` (environment or ``-DLIBXC_ROOT``; when set, only there, and a
wrong path is an error), a CMake package (``CMAKE_PREFIX_PATH``, system prefixes), ``pkg-config libxc``
(``PKG_CONFIG_PATH``), the standard library directories, ``/opt/etsf`` last. A system Libxc (Debian and Ubuntu:
``apt install libxc-dev``) is found without any variable. When none is found the build stops:

.. code-block:: text

   CMake Error at CMakeLists.txt:173 (message):
     Libxc was not found, and JSIESTA_USE_LIBXC is ON (the default).
     Without Libxc the meta-GGA (SCAN, R2SCAN, TPSS) and hybrid (HSE06, PBE0, B3LYP) functionals are not
     available: every input that asks for one is refused. Point the build to Libxc 5.1 to 7.x with one of
       LIBXC_ROOT=/path/to/libxc ...

**Building without Libxc** must be asked for: ``JSIESTA_USE_LIBXC=OFF pip install ./jsiesta`` or
``pip install ./jsiesta -C cmake.define.JSIESTA_USE_LIBXC=OFF``. The built-in LDA (CA/PZ, PW92) and GGA (PBE,
PBEsol) functionals then work; an input with a meta-GGA or a hybrid is refused with
``XC functional 'r2SCAN' needs Libxc, but the compiled library was built without it``.

**The installed library is tied to this machine.** It links ``libxc.so`` dynamically and records the directory
of the Libxc it was built against in its run path (RPATH), so it loads without ``LD_LIBRARY_PATH``; moving or
removing that Libxc breaks it (``libxc.so.12: cannot open shared object file``). A wheel built this way
(``pip wheel``, tag ``py3-none-linux_x86_64``) is therefore machine-specific: keep it for machines with the same
Libxc at the same path, and do not upload it to an index as a generic wheel. A Libxc from the system library
directories needs no run path.

**jaxlib at build and at run time.** The library includes only the XLA FFI header of jaxlib, a versioned C API.
The build uses the header of jaxlib 0.4.38, the oldest supported version (on Python 3.14, which has no jaxlib
0.4.38, the newest jaxlib); such a library runs with every later jaxlib. Measured: built with the 0.4.38 header
(FFI API 0.1), the library runs ``examples/si_bulk`` under jaxlib 0.10.2 (API 0.3) with the same energy; built
with the 0.10.2 header it is refused by jaxlib 0.4.38 at registration (``the handler's API version (0.3) is
incompatible with the framework's API version (0.1)``). No rebuild is needed when jaxlib is upgraded.

Route 2: development set-up
---------------------------

.. code-block:: bash

   git clone https://github.com/abotello00/jsiesta.git
   cd jsiesta

   make venv                              # .venv with the pinned dependencies, and jsiesta itself (editable)
   LIBXC_ROOT=/path/to/libxc make ffi     # builds cpp/build/libjsiesta_ffi.so

   source .venv/bin/activate
   jsiesta --version

``make venv`` installs the package in editable mode, which puts the ``jsiesta`` command in ``.venv/bin``. The
editable install does not run CMake: the library comes from ``make ffi`` and is found in ``cpp/build``, so
editing the C++ and running ``make ffi`` again is the whole cycle. (The editable hook of scikit-build-core also
puts the repository root on ``sys.path``, as ``pytest`` does through ``pythonpath``; the top-level tools of the
repository are then importable from that environment.) ``make ffi`` follows the same Libxc rule as pip: it stops
without Libxc unless ``JSIESTA_USE_LIBXC=OFF make ffi``. An existing ``cpp/build`` keeps the Libxc it found
first: delete ``cpp/build/CMakeCache.txt`` to switch. Without ``uv``:

.. code-block:: bash

   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-dev.txt
   pip install --no-deps -e .

The library is looked for in this order: ``JSIESTA_FFI_LIB`` (a path), ``jax_siesta/_lib`` of the installed
package (route 1), ``cpp/build`` of the source tree (route 2). ``jsiesta --info`` prints the list and marks the
file that was loaded.

Route 3: GPU build
------------------

.. code-block:: bash

   JSIESTA_ENABLE_CUDA=ON LIBXC_ROOT=/path/to/libxc pip install ./jsiesta     # route 1
   JSIESTA_ENABLE_CUDA=ON LIBXC_ROOT=/path/to/libxc make ffi                  # route 2
   # or: pip install ./jsiesta -C cmake.define.JSIESTA_ENABLE_CUDA=ON -C cmake.define.CMAKE_CUDA_ARCHITECTURES=90

The GPU build needs the CUDA toolkit (``nvcc``) and a CUDA-enabled ``jaxlib`` at run time; the default
architecture is ``80`` (A100). It runs the same algorithms as the CPU build. See :doc:`../user_guide/performance`.
The pip route of the GPU build has not been tried on a GPU machine yet; ``make ffi`` with
``-DJSIESTA_ENABLE_CUDA=ON`` is the configuration the GPU measurements were made with.

Check the installation
----------------------

.. code-block:: bash

   jsiesta --info
   cd examples/si_bulk
   jsiesta si.fdf --pseudo-dir ../pseudos

``--info`` lists the versions, the compiled library (with or without Libxc and CUDA), the optional packages and the
environment variables. The run should print an SCF table that converges in 5 iterations, a total energy of
-229.758552 eV and ``Job completed`` after about ten seconds. The first run of a new system compiles its functions;
the command keeps them in a cache, so the second run is faster (:ref:`compilation-cache`).

The environment variables jsiesta reads are listed in :ref:`environment-variables`. Troubleshooting the
installation: :doc:`../user_guide/troubleshooting`.
