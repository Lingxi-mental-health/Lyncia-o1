"""Release checks that run without the external scoring bundle."""

import pytest

from harness_rl.schema import assets


def test_missing_contract_explains_external_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ASSET_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="Supply the matching") as error:
        assets.load_contract("v5/risk_labels.json")
    assert isinstance(error.value.__cause__, FileNotFoundError)
