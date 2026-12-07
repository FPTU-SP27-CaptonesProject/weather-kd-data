import pytest

from wkd_data.fixtures import build_fixture_release


@pytest.fixture(scope="session")
def mirror(tmp_path_factory):
    """Processed fixture mirror holding releases/data-v4 (the raw toy mirror sits next to it)."""
    root = tmp_path_factory.mktemp("fx") / "processed"
    build_fixture_release(root)
    return root
