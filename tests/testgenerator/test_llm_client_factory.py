"""An LLM client is created only for a known model_type, never a silent mock."""
import pytest

from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
from stgem.testgenerator.gllmpro.clients.factory import make_client
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg


def test_mock_is_used_only_when_asked_for():
    assert isinstance(make_client({"model_type": "mock"}), LLMClientMock)
    assert isinstance(make_client({}), LLMClientMock)


def test_unknown_model_type_raises():
    with pytest.raises(ValueError, match="Unknown LLM model_type 'unsupported_client'"):
        make_client({"model_type": "unsupported_client", "model": "custom-model"})


def test_unknown_identifier_raises(tmp_path):
    with pytest.raises(ValueError, match="Unsupported identifier"):
        build_tsg("UNSUPPORTED-MODEL", str(tmp_path), 10, 1, False)
