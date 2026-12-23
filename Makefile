# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# eagle's gates, runnable from this repository alone. CI jobs call these targets.
#
#   make gate       the CPU legs CI runs: ruff + manifesto, the C++ gate (cpp mode, -Werror), every header on
#                   its own with two compilers, the CMake door, the tool-script tests and the docs (strict Sphinx, freshness)
#   make gate-gpu   the leg that needs a GPU: the C++ gate (cuda mode, -Werror)
#   make gate-all   both
#   make gate-wall  the wall-time rows alone, on the binary gate-cpp built: judged only on an idle machine with at least
#                   eight cores, so no other target and no CI job runs them
#
# Stages, for the inner loop and for CI jobs that run one leg: gate-lint gate-cpp gate-door-cmake gate-tools gate-docs gate-cpp-cuda
# (gate-door-cmake builds the CMake door in CPU mode with the door's own test rows; it needs AETHER_SRC and the facts of CPU_FACTS)
#
# SIBLINGS are explicit inputs: AETHER_SRC (the repository root), SITE_SRC (the landing
# site, which holds raptor_docs). Unset means the declared dependency from PyPI; AETHER_SRC has no PyPI form for the C++ legs and is
# required there. Nothing else outside this repository is read.
# TOOLCHAINS come from the environment and the gate fails loudly when one is missing: CXX (g++), CUDACXX (nvcc),
# CLANGXX (the second header compiler), and for the docs doxygen on PATH.
# GPU: GPU_RUN is the prefix the GPU runs are launched with (the GPU is held for the run only, never for a build),
# e.g. GPU_RUN="gpu_run.sh --gpu 1 taskset -c 2-7".
# GATE_JOBS (default 2) is passed to every build.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PYTHON      ?= python3
GATE_DIR    ?= build/gate
GATE_JOBS   ?= 2
GATE_REUSE  ?=
AETHER_SRC  ?=
SITE_SRC    ?=
# The facts of the build: aether's configure reads the facts header from a directory (CPU_FACTS_DIR in CPU mode, CUDA_FACTS_DIR in
# CUDA mode); the CMake door includes the header CPU_FACTS itself.
CPU_FACTS_DIR  ?=
CUDA_FACTS_DIR ?=
CPU_FACTS      ?=
# The IR contract's integer header (raptor_integers.h), a named input of every aether configure: its directory, by default the one
# in the raptor checkout RAPTOR_SRC.
RAPTOR_SRC     ?=
INTEGERS_DIR   ?= $(if $(RAPTOR_SRC),$(RAPTOR_SRC)/rs/core/include)
GPU_RUN     ?=
# The CPU legs compile device code for one architecture and never execute it (CI: sm_70).
CPU_CUDA_ARCH ?= 70

GD := $(abspath $(GATE_DIR))
export CMAKE_BUILD_PARALLEL_LEVEL := $(GATE_JOBS)
export PIP_DISABLE_PIP_VERSION_CHECK := 1
CONSTRAINTS := $(CURDIR)/ci/constraints.txt

# a tool the environment must provide: fail with its name, never guess a path
need = @command -v $(1) >/dev/null 2>&1 || { echo "gate: $(2) is not available ($(1)); set it in the environment" >&2; exit 2; }
need_aether = @[ -n "$(AETHER_SRC)" ] && [ -d "$(AETHER_SRC)/aether" ] || { echo "gate: AETHER_SRC (the aether repository root) is required for the C++ legs" >&2; exit 2; }
need_facts = @[ -d "$(CPU_FACTS_DIR)" ] && [ -f "$(CPU_FACTS)" ] || { echo "gate: CPU_FACTS_DIR (the directory of the facts header aether's configure reads) and CPU_FACTS (that header) are required" >&2; exit 2; }
need_integers = @[ -f "$(INTEGERS_DIR)/raptor_integers.h" ] || { echo "gate: INTEGERS_DIR (the directory holding the IR contract's raptor_integers.h; RAPTOR_SRC names its checkout) is required" >&2; exit 2; }
need_cxx = @[ "$(origin CXX)" != default ] || { echo "gate: CXX is not set in the environment (a g++ for the C++ legs)" >&2; exit 2; }
NVCC = $(or $(CUDACXX),$(if $(CUDA_PATH),$(CUDA_PATH)/bin/nvcc))
need_nvcc = @[ -n "$(NVCC)" ] && [ -x "$(NVCC)" ] || { echo "gate: no nvcc: set CUDACXX (or CUDA_PATH with bin/nvcc)" >&2; exit 2; }

.PHONY: help gate gate-gpu gate-all gate-all-cpu gate-fresh gate-lint gate-cpp gate-door-cmake gate-tools gate-docs gate-cpp-cuda gate-wall \
        gate-clean gate-doxygen sanitize-cpp tsan-cpp release-gate

help:
	@sed -n '4,20p' Makefile

# -- a fresh start ------------------------------------------------------------------------------------------------
gate-clean:
	@[ -n "$(GATE_DIR)" ] && [ "$(GD)" != "/" ] && [ "$(GD)" != "$(CURDIR)" ] || { echo "gate: refusing to remove '$(GD)'" >&2; exit 2; }
	rm -rf "$(GD)"

gate-fresh:
	@if [ -z "$(GATE_REUSE)" ]; then $(MAKE) --no-print-directory gate-clean; fi
	@mkdir -p "$(GD)"

# -- entry points -------------------------------------------------------------------------------------------------
# The legs are prerequisites in their stated order, so `make -k gate` reaches every leg after a red one; the order is kept
# serial (.NOTPARALLEL) because gate-fresh clears the directory every other leg writes into.
GATE_LEGS := gate-fresh gate-lint gate-cpp gate-door-cmake gate-tools gate-docs
.NOTPARALLEL: gate gate-gpu gate-all
gate: $(GATE_LEGS)
	@echo "gate: PASS"

gate-gpu: gate-fresh gate-cpp-cuda
	@echo "gate-gpu: PASS"

gate-all: gate-gpu gate-all-cpu

gate-all-cpu:
	$(MAKE) --no-print-directory gate GATE_REUSE=1

# the exported-symbol listing differs by system: GNU nm reads the dynamic table, Apple's lists the global defined symbols, each with
# the C underscore, which the comparison strips
ifeq ($(shell uname -s),Darwin)
DOOR_EXT := dylib
DOOR_NM := nm -gU
DOOR_SYM_PREFIX := _
else
DOOR_EXT := so
DOOR_NM := nm -D --defined-only
DOOR_SYM_PREFIX :=
endif

# -- the CMake door, CPU mode: it configures, builds and links, and exports exactly the eg_status functions eg_door.h declares (door.map
# only says eg_*). The facts header is the caller's, the rows the door's own. The Makefile build pins nvcc -arch sm_61; CMake follows CMAKE_CUDA_ARCHITECTURES.
gate-door-cmake:
	$(call need_aether)
	$(call need_cxx)
	$(call need_facts)
	$(call need_integers)
	mkdir -p "$(GD)"
	cmake -DAETHER_FACTS_DIR="$(CPU_FACTS_DIR)" -DAETHER_INTEGERS_DIR="$(INTEGERS_DIR)" -DAETHER_CPP_MODE=ON -DCMAKE_INSTALL_PREFIX="$(GD)/prefix_cpp" -B "$(GD)/aether_cpp" -S "$(AETHER_SRC)"
	cmake --install "$(GD)/aether_cpp"
	cmake -S . -B "$(GD)/door" -DEAGLE_BUILD_DOOR=ON -DEAGLE_CPP_MODE=ON -DEAGLE_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH="$(GD)/prefix_cpp" \
	      -DEAGLE_DOOR_FACTS="$(CPU_FACTS)"
	cmake --build "$(GD)/door" --target eagle_door -j$(GATE_JOBS)
	cmake --install "$(GD)/door" --prefix "$(GD)/prefix_door"
	for h in eg_door.h eg_unit_meta.h; do \
	  test -f "$(GD)/prefix_door/include/eagle/door/$$h" || { echo "gate-door-cmake: the door install lacks $$h" >&2; exit 1; }; \
	  $(CC) -std=c11 -Wall -Wextra -pedantic -Werror -fsyntax-only -x c "$(GD)/prefix_door/include/eagle/door/$$h"; \
	  $(CXX) -std=c++23 -Wall -Wextra -pedantic -Werror -fsyntax-only -x c++ "$(GD)/prefix_door/include/eagle/door/$$h"; \
	done
	sed -n 's/^eg_status \(eg_[a-z0-9_]*\)(.*/\1/p' eagle/door/eg_door.h | sort -u > "$(GD)/door_declared.txt"
	$(DOOR_NM) "$(GD)/door/libeagle_door.$(DOOR_EXT)" | awk '{print $$3}' | sed 's/^$(DOOR_SYM_PREFIX)//' | sort > "$(GD)/door_exported.txt"
	diff "$(GD)/door_declared.txt" "$(GD)/door_exported.txt" && echo "gate-door-cmake: the CMake door exports the $$(wc -l < "$(GD)/door_declared.txt") declared eg_ names and nothing else"

# -- lint ---------------------------------------------------------------------------------------------------------
gate-lint:
	mkdir -p "$(GD)"
	if [ ! -x "$(GD)/venv_lint/bin/python" ]; then $(PYTHON) -m venv "$(GD)/venv_lint"; fi
	"$(GD)/venv_lint/bin/python" -m pip install --quiet -c "$(CONSTRAINTS)" ruff
	# the tracked files only: the sibling checkouts CI places inside the workspace are linted by their own repositories
	"$(GD)/venv_lint/bin/ruff" check $$(git ls-files '*.py')
	bash tools/manifesto_check.sh CONTRIBUTING.md

# -- the C++ gate, host mode: the manifest-backed integrity gate and the header self-containment check -----------
gate-cpp:
	$(call need_aether)
	$(call need_facts)
	$(call need_integers)
	$(call need_cxx)
	@[ -n "$(CLANGXX)" ] && command -v "$(CLANGXX)" >/dev/null || { echo "gate: CLANGXX (the clang++ the header check runs) is not set in the environment" >&2; exit 2; }
	mkdir -p "$(GD)"
	cmake -DAETHER_FACTS_DIR="$(CPU_FACTS_DIR)" -DAETHER_INTEGERS_DIR="$(INTEGERS_DIR)" -DAETHER_CPP_MODE=ON -DCMAKE_INSTALL_PREFIX="$(GD)/prefix_cpp" -B "$(GD)/aether_cpp" -S "$(AETHER_SRC)"
	cmake --install "$(GD)/aether_cpp"
	cmake -B "$(GD)/cpp" -DCMAKE_PREFIX_PATH="$(GD)/prefix_cpp" -DFETCHCONTENT_QUIET=ON -DEAGLE_BUILD_TESTS=ON \
	      -DEAGLE_TEST_REPORT=ON -DEAGLE_DEBUG_MODE=ON -DEAGLE_WARN_AS_ERR=ON -DEAGLE_CPP_MODE=ON .
	cmake --build "$(GD)/cpp" -j$(GATE_JOBS)
	tests/check_gate.sh cpp "$(GD)/cpp/tests/eagle_tests"
	tests/check_headers.sh "$(CXX)" "$(GD)/prefix_cpp/include"
	AETHER_SRC="$(AETHER_SRC)" AETHER_FACTS_DIR="$(CPU_FACTS_DIR)" AETHER_INTEGERS_DIR="$(INTEGERS_DIR)" tests/packaging/check_consumer_flags.sh
	tests/check_headers.sh "$(CLANGXX)" "$(GD)/prefix_cpp/include"

gate-wall:
	@echo "gate-wall: these rows compare wall times; judge them only on an idle machine with at least eight cores"
	@[ -x "$(GD)/cpp/tests/eagle_tests" ] || { echo "gate-wall: no $(GD)/cpp/tests/eagle_tests: run make gate-cpp first" >&2; exit 2; }
	tests/check_gate.sh cpp "$(GD)/cpp/tests/eagle_tests" --wall

# -- the tool-script tests: the card, docs and profiling scripts under benchmarks/ and tools/, on raptor's conformance surface -----------------
gate-tools:
	mkdir -p "$(GD)"
	if [ ! -x "$(GD)/venv_tools/bin/python" ]; then $(PYTHON) -m venv "$(GD)/venv_tools"; fi
	PIP="$(GD)/venv_tools/bin/python -m pip"; \
	$$PIP install --quiet -c "$(CONSTRAINTS)" pytest numpy; \
	$$PIP install --quiet -c "$(CONSTRAINTS)" $(if $(SITE_SRC),"$(abspath $(SITE_SRC))",) raptor-core
	"$(GD)/venv_tools/bin/python" -m pytest -q -p no:cacheprovider tools/tests

# -- the docs: strict Sphinx is 0 warnings ----------------------------------------------------------------------------------
# Doxygen >= 1.10 parses the C++20 `requires` clauses. It comes from the environment (CI installs the pinned official
# release before this runs); the check is first, so an old doxygen fails in seconds, not after the notebooks.
gate-doxygen:
	@command -v doxygen >/dev/null 2>&1 || { echo "gate: doxygen is not on PATH (>= 1.10 needed)" >&2; exit 2; }
	@v="$$(doxygen --version | cut -d' ' -f1)"; [ "$$(printf '%s\n1.10\n' "$$v" | sort -V | head -1)" = 1.10 ] || \
	  { echo "gate: doxygen $$v is too old to parse the C++20 requires clauses; >= 1.10 is needed" >&2; exit 2; }

gate-docs: gate-doxygen
	@[ -n "$(SITE_SRC)" ] && [ -d "$(SITE_SRC)" ] || { echo "gate: SITE_SRC (the landing-site checkout holding raptor_docs) is required for the docs" >&2; exit 2; }
	mkdir -p "$(GD)"
	if [ ! -x "$(GD)/venv_docs/bin/python" ]; then $(PYTHON) -m venv "$(GD)/venv_docs"; fi
	grep -v '^raptor-docs' docs/requirements.txt > "$(GD)/docs-requirements.txt"
	PIP="$(GD)/venv_docs/bin/python -m pip"; \
	$$PIP install --quiet -c "$(CONSTRAINTS)" -r "$(GD)/docs-requirements.txt" "$(SITE_SRC)"
	export PATH="$(GD)/venv_docs/bin:$$PATH"; \
	$(MAKE) -C docs strict; \
	python -m raptor_docs.inventory docs/_build/html/objects.inv eagle; \
	python -m raptor_docs.fresh --check --site "$(SITE_SRC)"

# -- the GPU legs -------------------------------------------------------------------------------------------------
gate-cpp-cuda:
	$(call need_aether)
	$(call need_facts)
	$(call need_integers)
	$(call need_nvcc)
	$(call need_cxx)
	mkdir -p "$(GD)"
	cmake -DAETHER_FACTS_DIR="$(CUDA_FACTS_DIR)" -DAETHER_INTEGERS_DIR="$(INTEGERS_DIR)" -DAETHER_CPP_MODE=OFF -DCMAKE_CUDA_COMPILER="$(NVCC)" -DCMAKE_CUDA_HOST_COMPILER="$(CXX)" -DCMAKE_INSTALL_PREFIX="$(GD)/prefix_cuda" -B "$(GD)/aether_cuda" -S "$(AETHER_SRC)"
	cmake --install "$(GD)/aether_cuda"
	cmake -B "$(GD)/cuda" -DCMAKE_PREFIX_PATH="$(GD)/prefix_cuda" -DCMAKE_CUDA_COMPILER="$(NVCC)" -DCMAKE_CUDA_HOST_COMPILER="$(CXX)" -DFETCHCONTENT_QUIET=ON \
	      -DEAGLE_BUILD_TESTS=ON -DEAGLE_TEST_REPORT=ON -DEAGLE_DEBUG_MODE=ON -DEAGLE_WARN_AS_ERR=ON -DEAGLE_CUDA_ARCHS=native .
	cmake --build "$(GD)/cuda" -j$(GATE_JOBS)
	$(GPU_RUN) tests/check_gate.sh cuda "$(GD)/cuda/tests/eagle_tests"
	AETHER_SRC="$(AETHER_SRC)" AETHER_FACTS_DIR="$(CUDA_FACTS_DIR)" AETHER_INTEGERS_DIR="$(INTEGERS_DIR)" NVCC="$(NVCC)" CUDAHOSTCXX="$(CXX)" tests/packaging/check_consumer_flags_cuda.sh

# ======================================================================================================================
# The CI-only jobs. CI calls these; they are not part of `gate`. The commands are the ones the workflow carried.
# Inputs: AETHER_SRC (the root), the facts, BASE_SHA/HEAD_SHA; scratch lives under $(GD).
# ======================================================================================================================

# sanitize-cpp: the CPP_MODE suite under ASan+UBSan through the manifest gate, with three non-vacuity checks
sanitize-cpp:
	$(call need_aether)
	$(call need_facts)
	$(call need_integers)
	mkdir -p "$(GD)"
	cmake -DAETHER_FACTS_DIR="$(CPU_FACTS_DIR)" -DAETHER_INTEGERS_DIR="$(INTEGERS_DIR)" -DAETHER_CPP_MODE=ON -DCMAKE_INSTALL_PREFIX="$(GD)/prefix_san" -B "$(GD)/aether_san" -S "$(AETHER_SRC)"
	cmake --install "$(GD)/aether_san"
	cmake -B "$(GD)/san" -DCMAKE_PREFIX_PATH="$(GD)/prefix_san" -DFETCHCONTENT_QUIET=ON -DEAGLE_BUILD_TESTS=ON \
	      -DEAGLE_DEBUG_MODE=ON -DEAGLE_CPP_MODE=ON -DEAGLE_SANITIZERS=address,undefined .
	cmake --build "$(GD)/san" -j$(GATE_JOBS)
	{ nm -D "$(GD)/san/tests/eagle_tests"; nm "$(GD)/san/tests/eagle_tests"; } 2>/dev/null | grep -c __asan_init >/dev/null \
	  || { echo "RED: eagle_tests carries no __asan_init: this job is not sanitizing"; exit 1; }
	fail=0; \
	for pair in "heap-oob:AddressSanitizer: heap-buffer-overflow" "leak:LeakSanitizer: detected memory leaks" \
	            "uninit:runtime error: load of value" "shift-ub:runtime error: shift exponent"; do \
	  mode="$${pair%%:*}"; banner="$${pair#*:}"; \
	  set +e; ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	    "$(GD)/san/tests/eagle_canary" "$$mode" > "$(GD)/canary.out" 2>&1; rc=$$?; set -e; \
	  if [ "$$rc" -eq 0 ] || ! grep -q "$$banner" "$(GD)/canary.out"; then \
	    echo "RED: canary '$$mode' rc=$$rc, banner '$$banner' present: $$(grep -c "$$banner" "$(GD)/canary.out")"; cat "$(GD)/canary.out"; fail=1; \
	  else echo "canary '$$mode' tripped (rc=$$rc)"; fi; \
	done; exit $$fail
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	  LSAN_OPTIONS="suppressions=$(CURDIR)/tests/sanitize/lsan.supp" tests/check_gate.sh cpp "$(GD)/san/tests/eagle_tests"

# tsan-cpp: the host pool, schedule and concurrency rows under ThreadSanitizer; any report fails the row.
# clang by default: its TSan runtime ships with it (gcc-toolset may lack libtsan). The OpenMP runtime is not
# instrumented, so its own internals are not reported.
TSAN_ROWS ?= HostPoolTest.*:HostScheduleTest.*:ConcurrencyHost.*
TSAN_CXX  ?= $(or $(CLANGXX),$(CXX))
tsan-cpp:
	$(call need_aether)
	$(call need_facts)
	$(call need_integers)
	mkdir -p "$(GD)"
	cmake -DAETHER_FACTS_DIR="$(CPU_FACTS_DIR)" -DAETHER_INTEGERS_DIR="$(INTEGERS_DIR)" -DAETHER_CPP_MODE=ON -DCMAKE_INSTALL_PREFIX="$(GD)/prefix_cpp" -B "$(GD)/aether_cpp" -S "$(AETHER_SRC)"
	cmake --install "$(GD)/aether_cpp"
	cmake -B "$(GD)/tsan_cpp" -DCMAKE_CXX_COMPILER="$(TSAN_CXX)" -DCMAKE_PREFIX_PATH="$(GD)/prefix_cpp" -DFETCHCONTENT_QUIET=ON \
	      -DEAGLE_BUILD_TESTS=ON -DEAGLE_CPP_MODE=ON -DEAGLE_SANITIZERS=thread .
	cmake --build "$(GD)/tsan_cpp" -j$(GATE_JOBS) --target eagle_tests
	{ nm -D "$(GD)/tsan_cpp/tests/eagle_tests"; nm "$(GD)/tsan_cpp/tests/eagle_tests"; } 2>/dev/null | grep -c __tsan_init >/dev/null \
	  || { echo "RED: eagle_tests carries no __tsan_init: this job is not sanitizing"; exit 1; }
	TSAN_OPTIONS=halt_on_error=1:die_after_fork=0:ignore_noninstrumented_modules=1 timeout 1800 "$(GD)/tsan_cpp/tests/eagle_tests" \
	  --gtest_filter='$(TSAN_ROWS)' 2>&1 | tee "$(GD)/tsan_cpp.log"
	! grep -q "ThreadSanitizer" "$(GD)/tsan_cpp.log" && grep -q "PASSED  \] [1-9]" "$(GD)/tsan_cpp.log"

# release-gate: the PR label, the diff, the body and the tag agree. BASE_SHA and HEAD_SHA name the commits; the label
# and body come in as PR_LABELS and PR_BODY, as the script reads them
release-gate:
	@[ -n "$(BASE_SHA)" ] && [ -n "$(HEAD_SHA)" ] || { echo "gate: BASE_SHA and HEAD_SHA are required" >&2; exit 2; }
	bash tools/release_gate.sh "$(BASE_SHA)" "$(HEAD_SHA)"
