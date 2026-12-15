Contributing
============

Set-up
------

.. code-block:: bash

   make venv                           # environment and editable install
   LIBXC_ROOT=/path/to/libxc make ffi  # compiled kernels

Checks
------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Command
     - What it runs
   * - ``make lint``
     - ruff
   * - ``make typecheck``
     - mypy on ``jax_siesta`` and ``kg``
   * - ``make docs``
     - Doxygen, then Sphinx with warnings as errors (this site)
   * - ``make tutorials``
     - Executes the tutorial scripts and stores the notebooks with their outputs
   * - ``make kg``
     - Rebuilds the knowledge graph and the architecture diagrams
   * - ``make test``
     - pytest with JUnit output in ``reports/``
   * - ``make test-refs``
     - The same, but a missing external reference fails instead of skipping
   * - ``make check``
     - All of the above except the tutorials

The continuous integration runs ruff, mypy and the documentation build, installs the package with ``pip`` and
runs a CPU subset of the tests and the SIESTA parity tests against the frozen references (below), and publishes
this site from ``main``. The rest of the physics tests need SIESTA builds, pseudopotential sets that are not in
the repository or a GPU, so they run locally.

Frozen references
-----------------

A test marked ``@pytest.mark.frozen_reference("case", ...)`` compares jsiesta with SIESTA runs that are stored in
the repository, so it runs on every machine. ``tests/fixtures/references/siesta/<case>.json`` holds, per run, the exact
fdf input, the name and SHA-256 of each pseudopotential, SIESTA's version and build lines, the date, the parsed
results (energies and their components, Fermi levels, forces, stress, dipole, spin moment, Mulliken charges), an
excerpt of the standard output and small output files (``.FA``, and ``.EIG``/``.KP`` where a test reads them).
The ``.ion.xml`` tables SIESTA wrote are stored xz-compressed in ``tests/fixtures/references/siesta/basis`` (shared between
runs with the same table), so a test can use SIESTA's basis without SIESTA. The files contain no user name, host
name or home path; the regeneration refuses to write them otherwise.

``JSIESTA_REFS_MODE`` selects the mode:

``auto`` (default)
   live when the SIESTA binary of the test is configured (``JSIESTA_SIESTA_BIN`` or
   ``tests/external_refs.local.toml``), otherwise frozen.
``frozen``
   the stored run is written into the test directory in place of running SIESTA. If the test's input or a
   pseudopotential differs from the stored one, or the run is missing, the test fails with
   ``StaleReferenceError`` naming the regeneration command; it never falls back silently.
``live``
   SIESTA runs, jsiesta is compared with it, and the live output is checked against the stored run: the parsed
   numbers to 1e-5 (absolute), the stored output files token by token, and the basis tables to 1e-6 (relative).
   A difference fails with ``ReferenceDriftError``: a different SIESTA build, or a stored run that is out of date.
``freeze``
   SIESTA runs and the stored run is replaced; used by the regeneration command.

Regenerate with SIESTA configured::

   python -m jax_siesta.testing.freeze_references --all          # every case
   python -m jax_siesta.testing.freeze_references --case h2o_dipole --case si_d3
   python -m jax_siesta.testing.freeze_references --check        # completeness and privacy, no SIESTA

It runs the marked tests in ``freeze`` mode (so a test stores exactly the runs it uses) and removes basis tables no
run uses. A new comparison with SIESTA should use ``run_siesta_reference(..., reference="case/run")`` or
``run_siesta_directory(..., reference=...)`` and the marker, then be frozen and the JSON committed with the test.
The terminal summary of a pytest run lists which cross-code tests ran live and which from frozen references.

SCF tests compile large functions and can use several GB. On a workstation run them under a memory limit, for
example ``systemd-run --user --scope -p MemoryMax=6G .venv/bin/python -m pytest tests/test_app_interface.py``.

Conventions
-----------

**State is explicit.** Functions take what they need as arguments and return new objects; there are no module
globals holding simulation state.

**Stages sit behind protocols.** Extend by implementing a protocol of ``jax_siesta.core.protocols``.

**Compile once per shape.** Compiled functions live at module level and receive geometry-dependent arrays as
arguments. Do not close over arrays inside ``jax.jit``: they become constants of the executable.

**Docstrings are part of the code.** Every public function, class and module has the sections ``Theory``,
``Algorithm``, ``Invariants`` and ``SIESTA Mapping`` (plus ``Parameters`` and ``Returns`` where they apply), with
units stated. A test fails when a public entity lacks them. In these sections avoid a colon at the end of the
first sentence of a paragraph: the documentation builder reads ``text: more text`` as a definition.

**Every physics term gets an external check and an identity check.** Comparisons with SIESTA are frozen (see
*Frozen references*) so that they run everywhere. If the reference is not available on your machine, write the
test anyway with ``@pytest.mark.external_refs(...)`` and say that it has not run.

**Tests are small.** Seconds per test and under 1 GB: the smallest system that exercises the path, a low mesh
cutoff, one case per code path.

**Claims carry numbers.** A statement about accuracy or speed in a docstring or log names the system, the
machine and what was not measured.

Recording a change
------------------

A change that alters behaviour adds an entry ``D-NNN`` to ``logs/DECISIONS.md`` (why, decision, measured effect,
what was not checked), appends to ``logs/WORK_LOG.md`` and updates ``MEMORY.md`` (the status page of this site).

Adding to this documentation
----------------------------

* Hand-written pages are ``.rst`` files under ``docs/``; the API pages include fragments generated by
  ``docs/conf.py`` from the packages listed in ``API_SECTIONS``. A new package must be added to a section there
  (the build fails otherwise) and described in the introduction of that section.
* Tutorials are Python scripts in ``docs/tutorials`` in the "percent" format (``# %%`` cells). ``make
  tutorials`` converts them to notebooks and executes them; commit both the script and the notebook.
