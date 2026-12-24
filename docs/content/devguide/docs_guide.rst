Documentation guide
===================

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

eagle uses a two-layer documentation system:

* **Doxygen** — parses C++/CUDA headers and generates XML from Doxygen
  docstrings (``/** … */`` blocks).
* **Sphinx** — builds the HTML site from ``.rst`` files, pulling in the
  Doxygen XML via the **Breathe** extension.

The documentation source lives in ``docs/``.  HTML output goes to
``docs/_build/html/``.

Building the docs
-----------------

.. code-block:: bash

   cd docs/
   make doxygen html    # Doxygen XML, then the full Sphinx build
   make strict          # same, with -W --keep-going (0 warnings required)
   make linkcheck        # crawl every link 
   make livehtml         # watch + auto-rebuild (requires watchdog)
   make clean            # wipe _build/ and _doxybuild/

``make linkcheck`` crawls both internal and external links.

Open ``_build/html/index.html`` to view the result.

The family skin (font, stylesheets, favicons) and the capability map come from the ``raptor-docs``
package; ``docs/raptor_docs.toml`` holds this repo's settings and its list of generated files.
``python -m raptor_docs.fresh --check`` (run by CI) fails when one is stale; ``--write`` regenerates them. It also fails when
a copy of a file the package ships is back in ``docs/``.

Dependencies
------------

A lightweight conda environment ships as ``environment-light.yml``:

.. code-block:: bash

   micromamba create -p .envs/eagle_docs -f environment-light.yml -y

Or install with pip (the shared docs tooling, ``raptor-docs``, comes from the landing site; offline, use
``pip install ./site`` from a checkout of it):

.. code-block:: bash

   pip install -r docs/requirements.txt

Doxygen must also be on ``PATH``.

Writing docstrings
------------------

The project uses ``/** … */`` for documented public symbols. The one sanctioned
exception is ``/// @cond INTERNAL`` / ``/// @endcond``, used to exclude
internal-only code from Breathe's extraction — see the style specifics in
:doc:`../contributing/contributing` for where that pattern applies.

**Short (single-line) form:**

.. code-block:: cpp

   /** @brief Return the raw cudaStream_t handle. */
   const cudaStream_t& cuda() const;

**Long form (detail block):**

.. code-block:: cpp

   /**
    * @brief Re-tune the launch geometry of the instantiated graph.
    *
    * @param size  New logical size (active-sample count) for the replay.
    * @note Does not rebuild the graph; only updates node launch parameters.
    */
   void setLogicalSize(const idx_t& size);

Tag order: ``@brief`` → ``@tparam`` → ``@param`` → ``@return`` →
``@throws`` → ``@pre`` / ``@post`` → ``@note`` → ``@see``.

Hide internal helpers from Breathe with ``/// @cond INTERNAL`` /
``/// @endcond``, or place them under a ``detail/`` sub-directory (excluded in
``Doxyfile.in`` via ``EXCLUDE_PATTERNS``).

Adding a new page
-----------------

1. Create ``docs/content/<subfolder>/mypage.rst``.
2. Add to the appropriate toctree in ``docs/index.rst`` or the
   section landing page.
3. Use relative ``:doc:`` paths for cross-folder references:

   .. code-block:: rst

      :doc:`API reference </content/concepts-and-reference/cpp-api-reference>`    ← from modules/ to api/

4. Add a ``.. seealso::`` footer if the page has natural neighbours.
5. Add a ``.. contents::`` local TOC at the top if the page is long.
6. Run ``make doxygen html`` and check for Sphinx warnings.

Breathe directives
------------------

.. code-block:: rst

   .. doxygennamespace:: eagle::cuda
      :project: EAGLE
      :members:

   .. doxygenfile:: typedefs.h
      :project: EAGLE

   .. doxygenclass:: eagle::cuda::Graph
      :project: EAGLE
      :members:
