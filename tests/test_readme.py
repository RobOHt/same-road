import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))
import readme


def test_the_readme_says_what_the_results_say():
    assert (readme.ROOT / "README.md").read_text() == readme.render()
