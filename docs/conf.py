"""Sphinx configuration. The API pages are generated from kanok's docstrings."""

import kanok

project = "kanok"
author = "Kachain Fuangsung"
copyright = author
version = release = kanok.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # Google-style docstrings
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]
exclude_patterns = ["_build", "requirements.txt"]
templates_path = ["_templates"]

autosummary_generate = True
autosummary_imported_members = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
napoleon_numpy_docstring = False

myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3

nitpicky = True  # broken cross-references are warnings
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

copybutton_prompt_text = "$ "
html_theme = "furo"
html_title = f"kanok {release}"
html_theme_options = {
    # No edit/view buttons: the API pages are generated, so their sources aren't in the repository.
    "top_of_page_buttons": [],
    "light_css_variables": {"color-brand-primary": "#c2410c", "color-brand-content": "#c2410c"},
    "dark_css_variables": {"color-brand-primary": "#fb923c", "color-brand-content": "#fb923c"},
}
