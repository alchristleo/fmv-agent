import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmv.config import ROOT, build


@pytest.fixture
def make_cfg(tmp_path):
    def make(**over):
        values = yaml.safe_load((ROOT / "config.yaml").read_text("utf-8")) | {"window_title": "Test", "cooldown_s": 3.0, "decision_deadline_s": 3.0} | over
        return build(values, tmp_path)
    return make
