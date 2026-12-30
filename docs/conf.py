# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

# -- Make `_tools/gen_perf_pages.py` importable as a Sphinx extension (below).
sys.path.insert(0, os.path.abspath('_tools'))

# -- Project information -----------------------------------------------------

project = 'eagle'
copyright = '2026, Alessandro Masat'
author = 'Alessandro Masat'

# The version is the latest git tag (setuptools-scm), never written into the tree.


# -- Version and indexing ------------------------------------------------------
# The version shown is the release this build is for, never a development string (tools/docs_version.py). The sitemap
# and the canonical links come from html_baseurl; sphinx-sitemap adds the lastmod of each page from git history.
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "tools"))
import docs_version  # noqa: E402

release = version = docs_version.release_version(_pathlib.Path(__file__).resolve().parents[1])
html_baseurl = "https://amasat01.github.io/eagle/"
sitemap_url_scheme = "{link}"
try:
    import sphinx_sitemap  # noqa: F401
    _SITEMAP = True
except ImportError:   # docs/requirements.txt installs it; an offline local build goes without
    _SITEMAP = False

# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx_book_theme',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx_design',
    'myst_parser',          # markdown pages
    'breathe',              # Doxygen integration (C++ API)
    'sphinx_copybutton',
    'raptor_docs.sphinx',   # family skin: font, css, favicons, theme defaults, llms.txt
    'gen_perf_pages',       # regenerates content/_generated/*.md from the performance
                            # cards on builder-inited, so performance.md's includes are
                            # never stale (see docs/_tools/gen_perf_pages.py)
]

# MyST options — enable math and rich fencing
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]

# Breathe configuration — point to the Doxygen XML output
breathe_projects = {
    "EAGLE": os.path.abspath(os.path.join(os.path.dirname(__file__), '_doxybuild', 'xml'))
}
breathe_default_project = "EAGLE"
breathe_default_members = ('members',)
# The C door header is C: render it in the C domain, so its function-pointer typedefs and the structs that
# share a name with a function parse.
breathe_domain_by_file_pattern = {'*/door/eg_door.h': 'c'}

# Templates and exclusions
templates_path = ['_templates']
# content/_generated/*.md (gen_perf_pages.py's output) are {include}-d by
# performance.md, never toctree'd on their own -- excluded so a strict build
# does not warn about an orphan document.
exclude_patterns = ['_templates', '_build', '_doxybuild', '_tools', 'README.md',
                     'Thumbs.db', '.DS_Store', 'content/_generated']

# -----------------------------------------------------------------------------
# HTML output
# -----------------------------------------------------------------------------

html_theme = 'sphinx_book_theme'
html_static_path = ['_static']
html_extra_path = ['_redirects']   # stubs for tutorial URLs that were renumbered
# The family skin (raptor-tokens/theme/reveal.css, font) comes from raptor_docs.sphinx; this site adds its accent first
# and its own rules after.
html_css_files = ['site-accent.css', 'brand.css', 'perf-chart.css']

html_theme_options = {
    "repository_url": "https://github.com/amasat01/eagle",
    # One transparent logo file works on light AND dark pages (RAPTOR brand kit).
    "logo": {
        "image_light": "_static/brand/family_eagle.svg",
        "image_dark": "_static/brand/family_eagle.svg",
        "alt_text": "eagle",
    },
}

html_title = f"eagle — run a million per-sample kernels on CPU or GPU ({version})"

suppress_warnings = [
    "cpp.parse",
    "duplicate_declaration.cpp",
]

if _SITEMAP:
    extensions.append("sphinx_sitemap")


def setup(app):
    app.connect("build-finished", docs_version.sitemap_lastmod)   # each page's lastmod, from git, into sitemap.xml
