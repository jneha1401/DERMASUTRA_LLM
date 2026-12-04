"""Where the Lambda service's own code lives.

Two files needed this and each had its own hardcoded copy of the answer:
`framework/runner.py` for the production input builder, and `web/build.py`
for the quiz form's field catalogue. Both spelled out
REPO/Dermasutra_internal_dashboard_backend-main twice over, which is how the
backend happened to be unzipped on the machine this was written on - so
anyone who cloned that repository normally, getting a single directory, had
both files looking one level too deep. The runner refused to start and the
page quietly rebuilt with fewer dropdown options.

One resolver, used by both, that accepts either layout and takes an override.
"""

import os

MARKER = os.path.join("utils", "skin_summary_input.py")
NAME = "Dermasutra_internal_dashboard_backend-main"
ENV_VAR = "DERMASUTRA_BACKEND"


def candidates(repo_root):
    """Places the backend plausibly is, best guess first.

    `repo_root` is this repository's own directory.
    """
    parent = os.path.dirname(repo_root)
    return [
        os.environ.get(ENV_VAR, ""),
        os.path.join(parent, NAME, NAME),   # unzipped: doubled directory
        os.path.join(parent, NAME),         # git clone: single directory
        parent,                             # this repo sits inside the backend
        os.path.join(repo_root, NAME),      # cloned in, rather than beside
    ]


def find(repo_root):
    """The backend directory, or None if it is not where we can see it."""
    for cand in candidates(repo_root):
        if cand and os.path.isfile(os.path.join(cand, MARKER)):
            return cand
    return None


def find_or_default(repo_root):
    """Like find(), but returns the likeliest path so errors can name it."""
    return find(repo_root) or candidates(repo_root)[1]
