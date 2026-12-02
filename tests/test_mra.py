from core.schema import make_passage
from parsers.mra import merge_similar_sections, merge_social_handles


def passage(number, *, section, text, page_start=1, page_end=None,
            content_type="text", section_path=None):
    return make_passage(
        "mra", number, section=section, section_path=section_path or section,
        page_start=page_start, page_end=page_end, text=text,
        content_type=content_type,
    )


def test_similar_sections_merge_without_renumbering_survivors():
    first = passage(
        1, section="Original heading",
        text=("Our support team offers assistance to customers who need help while "
              "planning a rail journey. We can provide information about available "
              "support and explain the options for arranging it."),
        page_start=4,
        section_path="Travel > Original heading",
    )
    intervening = passage(
        2, section="Intervening heading", section_path="Travel > Intervening heading",
        text="A different piece of policy information.",
    )
    duplicate = passage(
        3, section="Updated heading", section_path="Travel > Updated heading",
        text=("Our support team offers assistance to customers who need help while "
              "planning a rail journey. We can provide information about the "
              "available support and explain options for arranging it. "
              "Contact our team for further information."),
        page_start=5,
    )
    following = passage(4, section="Another section", text="A separate policy applies.")

    merged = merge_similar_sections([first, intervening, duplicate, following])

    assert [item.chunk_id for item in merged] == ["mra-001", "mra-002", "mra-004"]
    assert merged[0].section == "Original heading"
    assert merged[0].page_end == 5
    assert merged[0].text.count("Our support team offers") == 1
    assert merged[0].text.count("We can provide information") == 1
    assert "Contact our team" in merged[0].text


def test_one_repeated_sentence_does_not_merge_unrelated_sections():
    first = passage(
        1, section="First section",
        text=("Our support team offers assistance to customers who need help while "
              "planning a rail journey."),
        section_path="Travel > First section",
    )
    second = passage(
        2, section="Second section",
        text=("Our support team offers assistance to customers who need help while "
              "planning a rail journey. " + " ".join(
                  ["Separate policy details describe unrelated station information."] * 4
              )),
        section_path="Travel > Second section",
    )

    assert merge_similar_sections([first, second]) == [first, second]


def test_social_handles_join_preceding_same_page_contact():
    contact = passage(
        10, section="Customer Relations", text="Telephone: 01234 567890",
        page_start=28, content_type="contact",
    )
    handles = passage(
        11, section="X (formerly known as Twitter)",
        text="@SouthernRailUK @GatwickExpress",
        page_start=28,
    )
    following = passage(12, section="Assisted Travel", text="Contact us for assistance.")

    merged = merge_social_handles([contact, handles, following])

    assert [item.chunk_id for item in merged] == ["mra-010", "mra-012"]
    assert merged[0].content_type == "contact"
    assert "X (formerly known as Twitter): @SouthernRailUK @GatwickExpress" in merged[0].text


def test_short_text_joins_neighbour_under_same_heading():
    from core.schema import make_passage
    from parsers.mra import merge_short_text

    def P(n, words, section, kind="text"):
        return make_passage("mra", n, section=section, section_path=section, page_start=12,
                            text=" ".join(f"w{i}" for i in range(words)), content_type=kind)

    out = merge_short_text([P(1, 77, "Advance"), P(2, 43, "Railcard"), P(3, 22, "Railcard", "contact"),
                            P(4, 39, "Railcard"), P(5, 29, "Ticket machines"), P(6, 47, "Ticket gates")])
    assert [(p.section, p.content_type, p.word_count()) for p in out] == [
        ("Advance", "text", 77), ("Railcard", "contact", 104),
        ("Ticket machines", "text", 29), ("Ticket gates", "text", 47)]
    assert [p.chunk_id for p in out] == ["mra-001", "mra-002", "mra-003", "mra-004"]
