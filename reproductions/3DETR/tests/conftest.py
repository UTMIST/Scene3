import os
from pathlib import Path

import pytest

# JAXTYPING=1 turns the jaxtyping annotations in src/model into runtime checks.
# It has to happen before src.model is imported, which is why it lives here and
# not in a test module. Plain `pytest` leaves it off and runs about 0.4 s faster.
if os.environ.get("JAXTYPING") == "1":
    try:
        import jaxtyping
    except ImportError:  # pragma: no cover - environment problem, not a test bug
        pytest.exit(
            "JAXTYPING=1 needs jaxtyping and beartype: "
            "python -m pip install -r requirements.txt",
            returncode=1,
        )
    jaxtyping.install_import_hook("src.model", "beartype.beartype")

DEFAULT_SCENE = (
    Path(__file__).resolve().parents[3] / "data/raw/SUNRGBD/kv1/b3dodata/img_0063"
)


def pytest_addoption(parser):
    parser.addoption(
        "--scene-dir",
        type=Path,
        default=DEFAULT_SCENE,
        help="Path to a raw SUN RGB-D scene.",
    )


@pytest.fixture(scope="module")
def scene_dir(pytestconfig):
    """Provide the requested scene or the local SUN RGB-D sample."""
    path = pytestconfig.getoption("--scene-dir")
    if not path.is_dir():
        pytest.fail(
            f"SUN RGB-D scene missing at {path}. Set --scene-dir to a local scene."
        )
    return path
