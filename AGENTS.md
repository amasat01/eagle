# eagle

eagle is the execution layer of a family of five: kernel launch, graph capture, the plugin registry and the batch runner, as a
header-only C++ core (`eagle/`) with a C door (`eagle/door/`). The same code runs on the host and the GPU. It builds on aether (sibling
checkout) and raptor's integer header; aerie embeds its door sources in the backend libraries, and hawk calls it only through them.

## Layout

- `eagle/`: the header-only core, one folder per idea (`cuda/` graph and launcher, `cpu/` its host twin, `exec/`, `filtering/`, `util/`, ...). `eagle/door/`: the C door.
- `plugin/`: the C++ plugin registry and interop headers. `tests/`: tests, `check_gate.sh`, name manifests `expected_tests_<mode>.txt`.
- `benchmarks/`, `tools/`, `examples/`: scripts and examples (tool tests: `tools/tests`). `cmake/`: CMake modules. `ci/`: `conformance.sh`, `constraints.txt`.
- `docs/`: Sphinx and Doxygen sources; `docs/examples/` are compiled and run by the `docs-check` CI job; `docs/_tools/` the page generators.

## Build and test

CPU build, as `make gate-cpp` does it (aether is a sibling checkout; `AETHER_SRC`, `CPU_FACTS_DIR` with `CPU_FACTS` the facts header, and `INTEGERS_DIR` or `RAPTOR_SRC` name the inputs):

- `make gate-cpp AETHER_SRC=... CPU_FACTS_DIR=... CPU_FACTS=... RAPTOR_SRC=... CXX=g++ CLANGXX=clang++` configures aether, installs it, builds eagle with `-DEAGLE_WARN_AS_ERR=ON -DEAGLE_CPP_MODE=ON`, and runs `tests/check_gate.sh cpp <build>/tests/eagle_tests`.
- `make gate` runs `gate-lint gate-cpp gate-door-cmake gate-tools gate-docs`; each leg runs alone as `make gate-<leg>`. `make gate-gpu` runs the CUDA leg (needs `CUDACXX`; `GPU_RUN` prefixes the GPU runs). `make gate-wall` runs the wall-time rows, judged only on an idle machine with at least eight cores.
- `gate-docs` needs `SITE_SRC` (landing-site checkout) and `doxygen` 1.10 or newer. `gate-tools` needs `pytest` and `numpy` (the Makefile installs them in its own venv).
- Never run `eagle_tests` or `ctest` bare: an empty run exits 0. `tests/check_gate.sh` checks the run and listing against `tests/expected_tests_<mode>.txt`; commit the manifest diff with your tests.
- Docs alone: `cd docs && make strict` (zero warnings), `make linkcheck`.

## Code standards

- C++: `.clang-format` (WebKit base, `ColumnLimit: 80`); format with `find eagle -name '*.h' -print0 | xargs -0 clang-format -i`. Classes `PascalCase`, functions `camelCase`, private data `member_`, template parameters `DataT`, `KernelFunc`.
- Python: `ruff.toml` (lint `F`, py39); check with `ruff check $(git ls-files '*.py')` (this is `make gate-lint`, which also runs `bash tools/manifesto_check.sh CONTRIBUTING.md`).
- Host and device agree: guard CUDA-only code with `#ifndef EAGLE_CPU_ONLY` and give it an OpenMP counterpart. `AETHER_DEVICEHOST()` marks host-and-device functions, `AETHER_KERNEL()` marks `__global__` kernels; internal helpers sit in a `detail` namespace wrapped in `/// @cond INTERNAL` ... `/// @endcond`.
- An added error code: an enumerator (a power of two) in `eagle::err::EagleErrorTypes` and its message in `eagle::err::errorMessages` (`eagle/util/DeviceError.h`).
- A door change is declared in `eagle/door/eg_door.h`, gets a test and a line in `CHANGELOG.md`; any change to a function, struct, enum value or flag moves `EG_DOOR_VERSION_MAJOR`, and nothing is appended within a major.

## Commits

One plain line that states what is true after the change. No trailers, no ticket ids. Every pull request to main carries one
label: `release:patch`, `release:minor`, `release:major`, `release:rc` or `release:none` (docs only).

## Reference of public names

`make -C docs strict` converts the Doxygen XML into `docs/_build/html/reference.jsonl`, one JSON object per line
(name, kind, sig, summary, text, file, line); the tool is `docs/_tools/ref_index.py`. The file is built, never committed. For hawk users, `python -m hawk guide` prints the usage guide of the whole stack.

## Never

- Do not hand-edit `eagle/door/test/meta_layout.h` and `door_layout.h`: `eagle/door/test/layout_pin.sh --write` generates them.
- Do not hand-edit `tests/expected_tests_*.txt`; regenerate them from a build and commit them with the tests.
- Do not run the test binary bare as the gate.
