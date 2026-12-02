"""Sphinx configuration of the jwstflow website, https://lwelzel.github.io/jwstflow/.

Build it locally with
    pip install -r docs/requirements.txt
    sphinx-build -b html docs docs/_build/html
and open docs/_build/html/index.html. The guides are the Markdown files in docs/ (MyST);
the API reference is generated from src/jwstflow by sphinx-autoapi, which reads the source
and imports neither jwstflow nor jwst. .github/workflows/static.yml builds and deploys it.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

project = "jwstflow"
author = "Lukas Welzel"
copyright = "2026, Lukas Welzel"
release = version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

extensions = [
    "myst_parser",          # the guides are Markdown
    "autoapi.extension",    # the API reference, from the source
    "sphinx_design",        # the cards of the landing page
    "sphinx_copybutton",    # a copy button on code blocks
    "sphinx_sitemap",       # sitemap.xml for search engines
    "sphinxext.opengraph",  # link previews
]
exclude_patterns = ["_build"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# -- API reference -------------------------------------------------------------------------------
autoapi_dirs = [str(ROOT / "src" / "jwstflow")]
autoapi_root = "api"
autoapi_add_toctree_entry = False   # listed once, in the sidebar's Reference section
autoapi_options = ["members", "show-inheritance", "show-module-summary", "imported-members"]
autoapi_member_order = "groupwise"
autoapi_python_class_content = "both"
default_role = "code"               # `name` in a docstring is code, not italics

# -- HTML ----------------------------------------------------------------------------------------
html_theme = "furo"
html_title = f"jwstflow {release}"
html_logo = "_static/jwstflow_logo_web.png"
html_favicon = "_static/favicon.png"
html_static_path = ["_static"]
html_copy_source = False
html_show_sourcelink = False
html_baseurl = "https://lwelzel.github.io/jwstflow/"
sitemap_url_scheme = "{link}"
ogp_site_url = html_baseurl
ogp_image = "_static/jwstflow_logo_web.png"
ogp_social_cards = {"enable": False}  # the image above is the card

_GITHUB_ICON = (
    '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">'
    '<path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17'
    ".55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68"
    "-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2"
    "-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18"
    " 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82"
    " 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15"
    '.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path></svg>'
)
html_theme_options = {
    # the logo's navy, and its gold in dark mode
    "light_css_variables": {"color-brand-primary": "#0e255c", "color-brand-content": "#1f4aa8"},
    "dark_css_variables": {"color-brand-primary": "#d9a72e", "color-brand-content": "#e3b950"},
    "footer_icons": [
        {"name": "GitHub", "url": "https://github.com/lwelzel/jwstflow", "html": _GITHUB_ICON, "class": ""},
    ],
}

# README.md and CHANGELOG.md link the guides on GitHub, where they are read as files; where the
# site includes them (Getting started, Changelog, the landing page), link the guide's page instead,
# titled by the page when the link's text is just the file name ([docs/guide.md](...)).
_GUIDE_ON_GITHUB = r"https://github\.com/lwelzel/jwstflow/blob/main/docs/(\w+)\.md"
_FILE_NAMED_LINK = re.compile(r"\[docs/\w+\.md\]\(" + _GUIDE_ON_GITHUB + r"(#[^)]*)?\)")


def _link_guides_on_the_site(app, relative_path, parent_docname, content):
    text = _FILE_NAMED_LINK.sub(r"[](\1.md\2)", content[0])
    content[0] = re.sub(_GUIDE_ON_GITHUB, r"\1.md", text)


def setup(app):
    app.connect("include-read", _link_guides_on_the_site)
