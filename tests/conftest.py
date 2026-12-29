import pytest

from agent_eval.environment import StoreEnvironment, Toolbox
from agent_eval.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


@pytest.fixture
def toolbox():
    return Toolbox(StoreEnvironment.load())
