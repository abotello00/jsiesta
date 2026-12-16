# jsiesta quality gates. `make check` is the CI entry point (docs/design/IMPLEMENTATION_PLAN.md §5.3, §5.4).
#
#   make venv      create .venv with pinned dependencies (uv)
#   make ffi       build cpp/build/libjsiesta_ffi (Libxc 5.1 to 7.x from LIBXC_ROOT, CMAKE_PREFIX_PATH or pkg-config;
#                  fails without Libxc unless JSIESTA_USE_LIBXC=OFF). `pip install .` builds the same library
#                  into the installed package instead (docs/getting_started/installation.rst)
#   make lint      ruff
#   make typecheck mypy on jax_siesta/ and kg/
#   make docs      doxygen + sphinx -W (warnings are errors)
#   make tutorials convert docs/tutorials/*.py to notebooks and execute them (needs `make ffi`; ~55 minutes, of which 40 for tutorials 12 and 13)
#   make kg        rebuild and atomically publish kg/current (also refreshes docs/architecture)
#   make test      full pytest suite, JUnit XML in reports/pytest.junit.xml
#   make test-refs same, but missing SIESTA references fail instead of skip
#   make kg-results re-ingest reports/pytest.junit.xml into the KG (pass/fail/skip per verified_by edge)
#   make refs-cache  run the SIESTA-parity tests that support replay and store each SIESTA run in refs_cache/
#   make features  rewrite the feature table of README.md from docs/features.toml (the docs build renders the rest)
#   make bench     set-up and SCF benchmarks on small cases (bench_setup, bench_scf), JSON in reports/bench/ (~5 min;
#                  run it in a memory-capped scope on a workstation; docs/user_guide/performance.rst)
#   make check     lint + typecheck + docs + kg + test + kg-results

PY      ?= .venv/bin/python
PYTEST  ?= $(PY) -m pytest
REPORTS := reports
# Tests that get all their SIESTA data through the replayable runners (run_siesta_reference / run_siesta_directory).
REFS_CACHE_TESTS := tests/test_siesta_parity.py tests/test_na_pair_exact.py tests/test_dispersion.py::test_d3_matches_siesta \
    tests/test_mgga_soc.py::test_pr_mgga_si_bulk_noncol_and_soc_parity

.PHONY: venv ffi lint typecheck docs tutorials features bench kg kg-results test test-refs refs-cache check clean

venv:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements-dev.txt
	uv pip install --python $(PY) --no-deps -e .

# ON (default): Libxc is required and configuring fails without it; JSIESTA_USE_LIBXC=OFF make ffi opts out.
JSIESTA_USE_LIBXC ?= ON

ffi:
	cmake -S cpp -B cpp/build -DJSIESTA_USE_LIBXC=$(JSIESTA_USE_LIBXC)
	cmake --build cpp/build -j

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy

docs:
	doxygen docs/Doxyfile > /dev/null
	$(PY) -m sphinx -W -q -b html docs docs/_build/html

# The tutorials are written as "percent" scripts (# %% cells). Each is converted to a notebook and executed, so the
# notebooks in the documentation always show real output. Commit the .py and the .ipynb together.
VENV_BIN := $(abspath $(dir $(PY)))
tutorials:
	cd docs/tutorials && for f in [0-9]*.py; do \
	    echo "== $$f"; \
	    $(VENV_BIN)/jupytext --quiet --to ipynb --set-kernel python3 $$f && \
	    PATH="$(VENV_BIN):$$PATH" $(VENV_BIN)/jupyter-execute --inplace --timeout=3600 $${f%.py}.ipynb || exit 1; \
	done

features:
	$(PY) docs/_features.py --readme

# Set-up cost and memory per stage (Si 8, 64 and 216 atoms SZ, Si 64 DZP with OMP_NUM_THREADS 1/2/4/8, a water
# box), the fitted exponents, and the SCF solve benchmarks a and b. One process per case, so each peak belongs to its
# case. Peak memory about 2 GB.
BENCH := $(REPORTS)/bench
bench:
	mkdir -p $(BENCH)
	for n in 8 64 216; do \
	    $(PY) -m jax_siesta.testing.bench_setup --system si --n $$n --basis SZ --json $(BENCH)/setup_si$${n}_SZ.json || exit 1; \
	done
	$(PY) -m jax_siesta.testing.bench_setup --system water --n 8 --basis DZP --json $(BENCH)/setup_water8_DZP.json
	$(PY) -m jax_siesta.testing.bench_setup --system si --n 64 --basis DZP --mesh-cutoff 80 --no-scf \
	    --thread-scan 1 2 4 8 --json $(BENCH)/threads_si64_DZP.json
	$(PY) -m jax_siesta.testing.bench_setup --json $(BENCH)/setup_fit.json \
	    --fit $(BENCH)/setup_si8_SZ.json $(BENCH)/setup_si64_SZ.json $(BENCH)/setup_si216_SZ.json
	$(PY) -m jax_siesta.testing.bench_scf --case a --json $(BENCH)/scf_a.json
	$(PY) -m jax_siesta.testing.bench_scf --case b --json $(BENCH)/scf_b.json
	for s in full partial; do \
	    for n in 64 216; do \
	        $(PY) -m jax_siesta.testing.bench_solve --system si --n $$n --basis SZ --solver $$s \
	            --json $(BENCH)/solve_si$${n}_SZ_$$s.json || exit 1; \
	    done; \
	    $(PY) -m jax_siesta.testing.bench_solve --system si --n 64 --basis DZP --solver $$s \
	        --json $(BENCH)/solve_si64_DZP_$$s.json || exit 1; \
	done

kg: docs
	$(PY) kg/build_kg.py

kg-results:
	$(PY) kg/build_kg.py --junit $(REPORTS)/pytest.junit.xml

test:
	mkdir -p $(REPORTS)
	$(PYTEST) -q -rfEs --durations=15 --junitxml=$(REPORTS)/pytest.junit.xml

test-refs:
	mkdir -p $(REPORTS)
	$(PYTEST) -q -rfEs --durations=15 --require-refs --junitxml=$(REPORTS)/pytest.junit.xml

# Fills refs_cache/ (JSIESTA_SIESTA_REF_CACHE) so the same tests can replay real SIESTA results on machines without a
# SIESTA binary (for example a GPU node). Only tests that obtain SIESTA data via run_siesta_reference or
# run_siesta_directory are cache-capable (REFS_CACHE_TESTS).
refs-cache:
	mkdir -p $(REPORTS) refs_cache
	JSIESTA_SIESTA_REF_CACHE=$(CURDIR)/refs_cache $(PYTEST) -q -rfEs --require-refs $(REFS_CACHE_TESTS) \
	    --junitxml=$(REPORTS)/pytest_refs_cache.junit.xml

check: lint typecheck kg test kg-results

clean:
	rm -rf docs/_build docs/_doxygen docs/_generated docs/tutorials/work .pytest_cache .mypy_cache .ruff_cache
