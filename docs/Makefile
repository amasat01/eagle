# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

# Minimal makefile for the eagle Sphinx + Doxygen documentation (C++ and the C door).

# `python -m sphinx`, not the bare `sphinx-build` script: in a layered env
# the `sphinx-build` console script on PATH can resolve to a different
# interpreter than the one that has the documentation requirements installed.
# `python -m` always runs under the interpreter PATH resolves `python` to.
SPHINXOPTS    ?=
SPHINXBUILD   ?= python -m sphinx
SOURCEDIR     = .
BUILDDIR      = _build
DOXYBUILDDIR  = _doxybuild

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile doxygen clean livehtml exampletest strict linkcheck

doxygen:
	@EAGLE_VERSION=$$(python3 -c "import setuptools_scm; print(setuptools_scm.get_version(root='..', fallback_version='0.0.0'))") && \
	EAGLE_VERSION="$$EAGLE_VERSION" doxygen Doxyfile.in
	python3 _tools/ref_index.py $(DOXYBUILDDIR)/xml $(BUILDDIR)/html/reference.jsonl --root .. \
	    --vendored plugin/dlpack.h

# Compile and run every docs example in its supported mode(s) and diff the
# output against the committed expectations. This is the "tested C++ cells"
# gate; the tutorials/examples pages literalinclude these same sources. The
# .cu builds run only where nvcc is on PATH (and need a GPU to run); the C++
# builds use the compiler in CXX (default g++), which must support OpenMP.
# The docs-check CI job runs it.
exampletest:
	CONDA_PREFIX=$${CONDA_PREFIX:?set CONDA_PREFIX to the prefix with eagle+aether installed} \
	    ./examples/run_examples.sh

# The CI/local integrity gate: 0 Sphinx warnings allowed (-W), but keep going
# past the first one so a single run reports every warning. Builds the
# Doxygen XML first (standalone-usable: `make strict` alone is enough, no
# separate `make doxygen` step needed) so every `breathe` directive resolves.
strict: doxygen
	@$(SPHINXBUILD) -b html -W --keep-going "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS) $(O)

# Crawl every link (internal + external). External links under
# amasat01.github.io/* 404 until the family's GitHub Pages flip — expected,
# not a failure; see docs/content/devguide/docs_guide.rst.
linkcheck: doxygen
	@$(SPHINXBUILD) -b linkcheck "$(SOURCEDIR)" "$(BUILDDIR)/linkcheck" $(SPHINXOPTS) $(O)

clean:
	rm -rf $(BUILDDIR) $(DOXYBUILDDIR)

# Watch for changes and auto-recompile (requires watchdog: pip install watchdog)
livehtml: Makefile
	watchmedo shell-command -p "*.rst;*.md;*.py" -R \
	    -c "make html" \
	    -i "$(BUILDDIR)/*;$(DOXYBUILDDIR)/*" \
	    --debug-force-polling .

# Catch-all target: route unknown targets to Sphinx.
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
