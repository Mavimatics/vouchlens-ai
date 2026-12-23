import pytest

from vouchlens.synth import generate


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    """A small engagement with every scenario at least once."""
    out = tmp_path_factory.mktemp("engagement")
    generate(out, seed=1, scale=0.1)
    return out
