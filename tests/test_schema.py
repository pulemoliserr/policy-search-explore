import json

import pytest

from core.schema import load_documents, load_jsonl, make_passage, save_jsonl


def good(**overrides):
    args = dict(section="Condition 30", section_path="Part F > Condition 30",
                page_start=22, text="If your train is cancelled you can claim a refund.")
    args.update(overrides)
    return make_passage("nrct", 1, **args)


def test_register_has_four_documents():
    assert set(load_documents()) == {"nrct", "atp", "mra", "fleet"}


def test_valid_passage_passes():
    p = good()
    p.validate()
    assert p.chunk_id == "nrct-001"
    assert p.version_id == "nrct-2025-11"
    assert p.page_end == 22


def test_optional_fields_left_out_when_empty():
    assert "operators" not in good().to_dict()
    assert good(operators=["thameslink"]).to_dict()["operators"] == ["thameslink"]


def test_invalid_passages_fail():
    with pytest.raises(ValueError, match="text is empty"):
        good(text="   ").validate()
    with pytest.raises(ValueError, match="page_end"):
        good(page_end=10).validate()
    with pytest.raises(ValueError, match="content_type"):
        good(content_type="table").validate()


def test_save_and_load_roundtrip(tmp_path):
    out = tmp_path / "nrct.jsonl"
    save_jsonl([good(), make_passage("nrct", 2, section="Condition 31", section_path="Part F > Condition 31",
                                     page_start=23, text="Second passage.")], out)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["chunk_id"] for r in rows] == ["nrct-001", "nrct-002"]
    assert load_jsonl(out)[1].section == "Condition 31"


def test_save_rejects_duplicates(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        save_jsonl([good(), good()], tmp_path / "x.jsonl")


def test_invisible_characters_are_removed():
    p = good(text="Website: \x07Senior Railcard\u00ad  page\u200b")
    assert p.text == "Website: Senior Railcard page"
    p.validate()


def test_invisible_characters_added_later_are_caught():
    p = good()
    p.text += " Email:\x07"          # e.g. a parser that appends text after make_passage()
    with pytest.raises(ValueError, match="invisible control characters"):
        p.validate()
