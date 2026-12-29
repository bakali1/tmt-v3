"""Hypothesis property-based fuzz tests for lightweight tools/ and core/ helpers.

Covers pure-Python, CPU-only, offline, deterministic functions verified on
``origin/main`` (``90d1e1b9``):
- ``tools/check_adr_index.py``: metadata-line parsing and fence/inline-code stripping
- ``tools/make_synth_facts.py``: deterministic generation, line-grammar invariants,
  and invalid-count rejection
- ``src/tmt3/core/frontend.py``: ``byte_encode`` / ``byte_decode`` roundtrip and
  invalid-id / invalid-UTF-8 rejection
- ``src/tmt3/core/param_roles.py``: role validation and ``tag_parameters`` contract
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(TOOLS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_adr_index  # noqa: E402
import make_synth_facts  # noqa: E402
from tmt3.core import frontend, param_roles  # noqa: E402

_SETTINGS = settings(max_examples=30, deadline=None)


# --------------------------------------------------------------------------- #
# tools/check_adr_index.py
# --------------------------------------------------------------------------- #


@given(
    prefix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs"), blacklist_characters="`~"),
        max_size=40,
    ),
    code=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs"), blacklist_characters="`~"),
        max_size=24,
    ),
    suffix=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs"), blacklist_characters="`~"),
        max_size=40,
    ),
)
@_SETTINGS
def test_fuzz_check_adr_index_scannable_lines_strips_inline_code(
    prefix: str, code: str, suffix: str
) -> None:
    text = f"{prefix}`{code}`{suffix}"
    rows = check_adr_index.scannable_lines(text)
    assert len(rows) == 1
    lineno, cleaned = rows[0]
    assert lineno == 1
    assert "`" not in cleaned
    assert cleaned == f"{prefix}{suffix}"


@given(
    fence=st.sampled_from(["```", "~~~"]),
    body=st.lists(
        st.text(
            alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs"), blacklist_characters="`~"),
            max_size=30,
        ),
        max_size=6,
    ),
    after=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Zs"), blacklist_characters="`~"),
        max_size=30,
    ),
)
@_SETTINGS
def test_fuzz_check_adr_index_scannable_lines_skips_fenced_blocks(
    fence: str, body: list[str], after: str
) -> None:
    lines = [fence, *body, fence, after]
    rows = check_adr_index.scannable_lines("\n".join(lines))
    assert rows == ([(len(lines), after)] if after else [])


@given(
    items=st.lists(
        st.one_of(
            st.integers(min_value=1, max_value=99).map(lambda n: f"D{n}"),
            st.integers(min_value=1, max_value=99).map(lambda n: f"§0.{n}"),
        ),
        max_size=8,
    ),
    prose=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\n"),
        max_size=30,
    ),
)
@_SETTINGS
def test_fuzz_check_adr_index_claimed_items_metadata_only(
    items: list[str], prose: str
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ADR-9999-fuzz.md"
        content = (
            f"# Fuzz ADR\n"
            f"Prose mentioning D1 and §0.1 {prose}\n"
            f"- **Plan items:** {', '.join(items)}\n"
        )
        path.write_text(content, encoding="utf-8")
        assert check_adr_index.claimed_items(path) == items


# --------------------------------------------------------------------------- #
# tools/make_synth_facts.py
# --------------------------------------------------------------------------- #


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    train_per_domain=st.integers(min_value=1, max_value=3),
    eval_facts=st.integers(min_value=1, max_value=4),
)
@_SETTINGS
def test_fuzz_make_synth_facts_determinism_and_grammar(
    seed: int, train_per_domain: int, eval_facts: int
) -> None:
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        s1 = make_synth_facts.build(
            d1, seed=seed, train_per_domain=train_per_domain, eval_facts=eval_facts
        )
        s2 = make_synth_facts.build(
            d2, seed=seed, train_per_domain=train_per_domain, eval_facts=eval_facts
        )
        assert s1 == s2
        assert s1["train_cards"] == train_per_domain * len(make_synth_facts.DOMAINS)
        assert s1["eval_cards"] == eval_facts

        train_lines = (Path(d1) / "synth_train.txt").read_text(encoding="utf-8").splitlines()
        assert train_lines[0].startswith("# ")
        for line in train_lines[1:]:
            parts = line.split("|")
            assert len(parts) == 4
            assert parts[0] == "card"
            assert parts[2] in make_synth_facts.DOMAINS

        eval_lines = (Path(d1) / "synth_fact_eval.txt").read_text(encoding="utf-8").splitlines()
        for line in eval_lines:
            if line.startswith("#"):
                continue
            parts = line.split("|")
            if parts[0] == "card":
                assert len(parts) == 4
            elif parts[0] == "query":
                assert len(parts) == 6
                assert parts[3] in ("exact_span", "generation")
            else:
                pytest.fail(f"unexpected line prefix: {line!r}")


@given(
    train_per_domain=st.integers(min_value=-10, max_value=0),
    eval_facts=st.integers(min_value=-10, max_value=5),
)
@_SETTINGS
def test_fuzz_make_synth_facts_rejects_nonpositive_counts(
    train_per_domain: int, eval_facts: int
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="must be positive"):
            make_synth_facts.build(
                tmp, seed=0, train_per_domain=train_per_domain, eval_facts=eval_facts
            )


# --------------------------------------------------------------------------- #
# src/tmt3/core/frontend.py
# --------------------------------------------------------------------------- #


@given(text=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=128))
@_SETTINGS
def test_fuzz_frontend_byte_roundtrip_unicode_and_control(text: str) -> None:
    ids = frontend.byte_encode(text)
    assert all(isinstance(i, int) and 0 <= i <= 255 for i in ids)
    assert frontend.byte_decode(ids) == text


@given(bad_id=st.one_of(st.integers(max_value=-1), st.integers(min_value=256)))
@_SETTINGS
def test_fuzz_frontend_byte_decode_rejects_out_of_range(bad_id: int) -> None:
    with pytest.raises(ValueError):
        frontend.byte_decode([bad_id])


@given(lead=st.integers(min_value=0xC0, max_value=0xFF))
@_SETTINGS
def test_fuzz_frontend_byte_decode_rejects_invalid_utf8(lead: int) -> None:
    with pytest.raises(UnicodeDecodeError):
        frontend.byte_decode([lead])


# --------------------------------------------------------------------------- #
# src/tmt3/core/param_roles.py
# --------------------------------------------------------------------------- #


@given(role=st.text(max_size=24).filter(lambda s: s not in param_roles.ROLES))
@_SETTINGS
def test_fuzz_param_roles_check_role_rejects_unknown(role: str) -> None:
    with pytest.raises(ValueError, match="unknown parameter role"):
        param_roles._check_role(role, "fuzz")


@given(role=st.sampled_from(param_roles.ROLES))
@_SETTINGS
def test_fuzz_param_roles_tag_parameters_accepts_declared_mapping(role: str) -> None:
    sentinel = object()

    class _Block:
        def parameters(self):
            return {role: [sentinel]}

    tagged = param_roles.tag_parameters(_Block())
    assert tuple(tagged.keys()) == param_roles.ROLES
    assert tagged[role] == [sentinel]
    for other in param_roles.ROLES:
        if other != role:
            assert tagged[other] == []


@given(
    role_a=st.sampled_from(param_roles.ROLES),
    role_b=st.sampled_from(param_roles.ROLES),
)
@_SETTINGS
def test_fuzz_param_roles_shared_param_conflict(role_a: str, role_b: str) -> None:
    shared = object()

    class _Block:
        def parameters(self):
            return {role_a: [shared], role_b: [shared]}

    if role_a == role_b:
        tagged = param_roles.tag_parameters(_Block())
        assert tagged[role_a] == [shared]
    else:
        with pytest.raises(ValueError, match="shared across roles"):
            param_roles.tag_parameters(_Block())


@given(obj=st.one_of(st.integers(), st.text(max_size=16), st.none()))
@_SETTINGS
def test_fuzz_param_roles_tag_parameters_rejects_invalid_objects(obj: object) -> None:
    with pytest.raises(TypeError, match="cannot tag"):
        param_roles.tag_parameters(obj)
