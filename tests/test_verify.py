"""Unit tests for quote normalisation and verification in src/verify.py."""

from src.verify import normalise, quote_exists

SOURCE_A = (
    "## 3. Entitlement\n"
    "- Full-time employees receive **20 working days** of paid annual leave per "
    "calendar year after completing probation.\n"
    "- Employees with more than 5 years of continuous service receive **25 working days**.\n"
)

SOURCE_B = (
    "## 3. Approvals\n"
    "- Items up to NGN 50,000: line manager approval.\n"
    "- Items **above NGN 50,000**: line manager **and** Finance approval.\n"
)


def test_bold_stripped_quote() -> None:
    assert quote_exists(
        "Full-time employees receive 20 working days of paid annual leave",
        SOURCE_A,
    ) is True


def test_bold_intact_quote() -> None:
    assert quote_exists(
        "Full-time employees receive **20 working days** of paid annual leave",
        SOURCE_A,
    ) is True


def test_partial_bullet_quote() -> None:
    assert quote_exists(
        "Items above NGN 50,000: line manager and Finance approval.",
        SOURCE_B,
    ) is True


def test_wrong_number_wrong_source_returns_false() -> None:
    assert quote_exists(
        "Domestic hotels: maximum NGN 80,000 per night.",
        SOURCE_B,
    ) is False


def test_case_mismatch_returns_false() -> None:
    assert quote_exists(
        "full-time employees receive 20 working days",
        SOURCE_A,
    ) is False


def test_empty_quote_returns_false() -> None:
    assert quote_exists("", SOURCE_A) is False
    assert normalise("  **#-**  ") == ""