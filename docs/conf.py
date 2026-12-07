# Configuration file for the Sphinx documentation builder.
import os
import sys
from importlib import metadata as _metadata

# Make the package importable for autoapi
sys.path.insert(0, os.path.abspath("../src"))

# -- Project information -------------------------------------------------------
project = "MolCraftDiffusion"
copyright = "2025-2026, pregHosh"
author = "pregHosh"
try:
    release = _metadata.version("molcraftdiffusion")
except _metadata.PackageNotFoundError:
    release = "1.7.0"

# -- General configuration -----------------------------------------------------
user_docs_only = os.environ.get("MOLCRAFT_DOCS_USER_ONLY") == "1"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_sitemap",
    "sphinx_design",
]

# Generated API pages reflect docstrings from many integrated upstream models.
# Their warnings remain visible in the full build, while CI checks the
# hand-written, user-facing documentation strictly and deterministically.
if not user_docs_only:
    extensions.extend(["sphinx.ext.intersphinx", "autoapi.extension"])

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "tasklist",
]
myst_heading_anchors = 3

# autoapi: point at the src layout
autoapi_dirs = ["../src/MolecularDiffusion"]
autoapi_type = "python"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_python_class_content = "both"
autoapi_member_order = "groupwise"
autoapi_python_use_implicit_namespaces = True
autoapi_add_toctree_entry = False   # we add it manually via api.md
autoapi_ignore = [
    "*/assets/*",  # vendored third-party code (scscore etc.)
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "drug_design/**"]
if user_docs_only:
    exclude_patterns.extend(
        [
            "api.md",
            "autoapi/**",
            "adding_new_models.md",
            "eval_protocols.md",
            "platform_index.md",
            "agentic_systems_spec/**",
            "model_integrations/**",
            # Same class of file as model_integrations above: per-model working
            # ledgers, not user docs. They are in no toctree, so without this
            # the strict user-only build fails the moment one is committed.
            "model_novel/**",
        ]
    )

suppress_warnings = [
    "myst.xref_missing",
    "autoapi.python_import_resolution",
    "toc.not_readable",
    "design.card_legacy",
]

# Sitemap / SEO
html_baseurl = "https://preghosh.github.io/MolCraftDiffusion/"
sitemap_url_scheme = "{link}"

# -- Options for HTML output ---------------------------------------------------
html_theme = "furo"
html_title = "MolCraftDiffusion"
html_logo = "_static/logo.png"

html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_extra_path = ["google093a72c24f91da74.html"]

html_meta = {
    "description": "MolCraftDiffusion is a modular open-source platform for 3D molecular generation (diffusion, flow matching, SBDD, conformers, transition states, spectra), property prediction, and automated evaluation across 35+ architectures.",
    "keywords": "MolCraftDiffusion, 3D molecular generation, molecular design, diffusion models, flow matching, structure-based drug design, SBDD, conformer generation, transition state generation, equivariant neural networks, inverse design, computational chemistry, cheminformatics, drug discovery, PyTorch Geometric",
    "twitter:card": "summary_large_image",
    "twitter:title": "MolCraftDiffusion — Modular 3D Molecular Generation Platform",
    "twitter:description": "35+ 3D molecular diffusion & flow-matching architectures across 8+ computational chemistry domains behind one Hydra CLI.",
    "twitter:image": "https://raw.githubusercontent.com/pregHosh/MolCraftDiffusion/main/images/overview.png",
}

# Link checking is part of documentation CI. Avoid anchor checks because many
# scientific publishers generate anchors dynamically.
linkcheck_anchors = False
# 20s was not enough for zenodo.org, which reliably read-timed-out and, under
# -W, failed the whole docs job.
linkcheck_timeout = 60
# The reference lists resolve ~40 arxiv.org URLs. Fired 5-wide from a shared
# CI runner IP that reads as a burst and earns a 429, which -W turns into a
# build failure -- so check them slowly and retry patiently instead.
linkcheck_workers = 2
linkcheck_retries = 4
linkcheck_ignore = [
    # These publisher pages are valid but reject automated link-check requests.
    r"https://chemrxiv\.org/.*",
    r"https://doi\.org/10\.26434/chemrxiv-2024-882hh",
    r"https://doi\.org/10\.1093/bib/bbad435",
    # ACS resolves every 10.1021 DOI to pubs.acs.org, which 403s bots.
    r"https://doi\.org/10\.1021/.*",
    r"https://pubs\.acs\.org/doi/10\.1021/jacs\.5c19960",
    # Nature resolves every 10.1038 DOI to nature.com, which 403s bots -- same
    # situation as the ACS entry above.
    r"https://doi\.org/10\.1038/.*",
    # OpenReview answers automated requests with a bot-challenge redirect
    # (/forum -> /challenge?redirect=...), never the paper.
    r"https://openreview\.net/.*",
]

html_theme_options = {
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/pregHosh/MolCraftDiffusion",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#3A94D8",
        "color-brand-content": "#2E7DB8",
        "color-admonition-title--note": "#3A94D8",
        "color-admonition-title-background--note": "rgba(58, 148, 216, 0.12)",
        "color-admonition-title--tip": "#1F9D7A",
        "color-admonition-title-background--tip": "rgba(31, 157, 122, 0.12)",
        "font-stack": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', 'Fira Code', ui-monospace, monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#6BB6EB",
        "color-brand-content": "#7CC0EE",
        "color-admonition-title--note": "#6BB6EB",
        "color-admonition-title-background--note": "rgba(107, 182, 235, 0.14)",
        "color-admonition-title--tip": "#4AC4A0",
        "color-admonition-title-background--tip": "rgba(74, 196, 160, 0.14)",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/pregHosh/MolCraftDiffusion",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0"
                     viewBox="0 0 16 16" height="1em" width="1em">
                    <path fill-rule="evenodd"
                          d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                          0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13
                          -.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66
                          .07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15
                          -.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0
                          1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82
                          1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01
                          1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
                    />
                </svg>
            """,
            "class": "",
        },
    ],
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}


def add_architecture_browser(app, pagename, templatename, context, doctree):
    if pagename == "architectures":
        app.add_js_file("architecture-browser.js", defer="defer")


def setup(app):
    app.connect("html-page-context", add_architecture_browser)
