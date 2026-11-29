"""call me maybe: turn natural-language prompts into JSON function calls.

The package uses Qwen/Qwen3-0.6B with constrained decoding, so every
generated call is valid JSON that follows the function definitions.

Importing the package also prepares the environment on 42 machines: if
the user's sgoinfre folder exists, HF_HOME is pointed to a cache folder
inside it, so the model files are not downloaded into the home folder.
An HF_HOME that is already set is kept as it is.
"""

import os

__version__ = "1.0.0"
__author__ = "manferre"

_user: str | None = os.environ.get("USER")

if _user:
    _sgoinfre: str = f"/sgoinfre/{_user}"

    if os.path.isdir(_sgoinfre):
        os.environ.setdefault("HF_HOME", f"{_sgoinfre}/call_me_maybe/hf_cache")
