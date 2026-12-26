# Contributing

The manifesto behind [How we build](https://amasat01.github.io/raptor/content/principles.html):

<!-- manifesto:begin -->
Bloat is future technical debt.<br>
Excessive abstraction hides reality.<br>
Focus and clear boundaries promote flexibility and seamless integration.<br>
Efficiency safeguards portability and scale.<br>
Performance unlocks capabilities.<br>
Rigor earns trust.<br>
Simplicity enables discovery.
<!-- manifesto:end -->

Read [How we build](https://amasat01.github.io/raptor/content/principles.html) first: the twelve rules every pull request in the
family is read against, plus the style, release and license terms.

**This repo:** the execution layer. Kernel launch, graph capture, the plugin registry and the batch runner, with a header-only C++
core and a C door. The same code runs on the host and the GPU.

## Build and run the gate

C++ (CPU build shown, as in `.github/workflows/ci.yml`; drop `-DEAGLE_CPP_MODE=ON` for CUDA). aether is a sibling checkout:

```bash
cmake -DAETHER_CPP_MODE=ON -DCMAKE_INSTALL_PREFIX=$PWD/__install -B ../aether/build -S ../aether
cmake --install ../aether/build
cmake -B build -DCMAKE_PREFIX_PATH=$PWD/__install -DEAGLE_BUILD_TESTS=ON -DEAGLE_DEBUG_MODE=ON -DEAGLE_WARN_AS_ERR=ON -DEAGLE_CPP_MODE=ON .
cmake --build build -j"$(nproc)"
tests/check_gate.sh cpp build/tests/eagle_tests     # or: cuda
```

Never run the test binary or `ctest` bare. eagle has no `ctest` wiring, and an empty run exits 0. `tests/check_gate.sh` checks the run
and the listing against `tests/expected_tests_<mode>.txt`; commit the manifest diff with your tests. It leaves out the rows that time
two arms against each other (`HostScheduleWall`): `make gate-wall` runs them, and only an idle machine with at least eight cores judges them.

The door (`eagle/door/`): `cmake -S . -B build -DEAGLE_BUILD_DOOR=ON ...`, then `cmake --build build --target eagle_door`; `make gate-door-cmake` does it and checks the exported names.

The tool scripts under `benchmarks/` and `tools/`: `make gate-tools`.

Docs: `cd docs && make strict` (zero warnings), `make linkcheck` for links. Toolchain and docstring style: [Documentation guide](https://amasat01.github.io/eagle/content/devguide/docs_guide.html).

## Where things live

- `eagle/`: the header-only C++ core, one folder per idea (`cuda/` graph and launcher, `cpu/` its host twin, `exec/`, `filtering/`, `util/`).
- `eagle/door/`: the C door.
- `plugin/`: the C++ plugin registry. `tests/`: C++ tests and the gate manifests.
- Docs: `docs/content/`; examples compiled by the docs gate: `docs/examples/`.
- Adding an error code: [Developer guide](https://amasat01.github.io/eagle/content/devguide/dev_guide.html).

## What a PR here must show

- **Host and device agree.** Guard CUDA-only code with `#ifndef EAGLE_CPU_ONLY` and give it an OpenMP counterpart.
- **The door stays additive.** A new door function is declared in `eagle/door/eg_door.h`, gets a test and a line in `CHANGELOG.md`.
- The family checklist from [How we build](https://amasat01.github.io/raptor/content/principles.html), nothing more.

## Style specifics

- Classes `PascalCase`, functions `camelCase`, private data `member_`, template parameters `DataT`, `KernelFunc`.
- Run the repo's `.clang-format`: `find eagle -name '*.h' -print0 | xargs -0 clang-format -i`.
- `DEVICEHOST()` marks host-and-device functions, `KERNEL()` marks `__global__` kernels. Internal helpers go in a `detail`
  namespace wrapped in `/// @cond INTERNAL` ... `/// @endcond`.
- A new error code: add an enumerator (a power of two) to `eagle::err::EagleErrorTypes` and its message to
  `eagle::err::errorMessages` in `eagle/util/DeviceError.h`; raise it with `EAGLE_GPU_THROW` or `EAGLE_GPU_ASSERT`.

## Release

Every pull request to main carries one label: `release:patch`, `release:minor`, `release:major`, `release:rc`, or `release:none` for a docs-only change. The version is the latest `vX.Y.Z` git tag plus that label; nothing in the tree holds it. The pull request body is the release note. The whole flow is in [RELEASING.md](https://github.com/amasat01/raptor/blob/main/RELEASING.md).
