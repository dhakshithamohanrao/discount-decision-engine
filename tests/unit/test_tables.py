"""The documents must show exactly the numbers in the results files."""

import pytest

from engine.paths import REPORTS, ROOT
from engine.tables import MARK, fill, percent

DOCUMENTS = [p for p in (ROOT / "README.md", ROOT / "README.de.md") if p.exists()]
DOCUMENTS += sorted(REPORTS.glob("*.md"))


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: p.name)
def test_documents_match_the_results(path):
    text = path.read_text(encoding="utf-8")
    assert fill(text) == text


def test_a_table_is_replaced_between_its_marks():
    text = "a\n<!-- table:coupons -->\nold\n<!-- /table -->\nb"
    new = fill(text)
    assert "old" not in new and "Personal choice" in new
    assert MARK.search(new) and new.startswith("a\n") and new.endswith("\nb")


def test_percent_uses_a_real_minus_sign():
    assert percent({"value": -0.012, "low": -0.03, "high": 0.01}, True) == "−1.2 (−3.0 to +1.0)"
