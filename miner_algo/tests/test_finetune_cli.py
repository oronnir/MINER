import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_config_yaml_with_removed_key(celeb_root, tmp_path):
    pytest = __import__("pytest")
    pytest.importorskip("yaml")
    cfg = tmp_path / "c.yml"
    cfg.write_text("tau: 0.07\nweight_decay_bias: 0.05\nnum_workers: 0\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "tests"), str(ROOT)])}
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "finetune.py"), "--dataset", "celeb_light",
                          "--root", str(celeb_root), "--model", "test_trainer:Tiny", "--config", str(cfg),
                          "--output", str(tmp_path / "run"), "--device", "cpu", "--eval-only"],
                         capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ignoring 'weight_decay_bias'" in out.stdout
