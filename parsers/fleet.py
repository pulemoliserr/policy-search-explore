
from __future__ import annotations

import pymupdf

from core.schema import ROOT, Passage, load_documents, make_passage, save_jsonl

DOC_ID = "fleet"

REQUIRED_HEADERS = {
    "brand": "brand",
    "class of train": "class",
    "routes": "routes",
}

OPERATOR_NAMES = {
    "southern": "southern",
    "gatwick express": "gatwick_express",
    "great northern": "great_northern",
    "thameslink": "thameslink",
}


def clean_cell(page, cell) -> str:
    """Extract cell text and normalise whitespace.

    A heading split over two lines after a slash ("Scooter/" + "mobility aid ...")
    is joined back without a space.
    """
    if cell is None:
        return ""

    return " ".join(page.get_textbox(cell).split()).replace("/ ", "/")


def normalise_header(header: str) -> str:
    """Normalise a table header for matching."""
    return " ".join(header.split()).casefold()


def parse(pdf_path) -> list[Passage]:
    passages: list[Passage] = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            finder = page.find_tables()

            if not finder.tables:
                continue

            for table in finder.tables:
                if not table.rows:
                    continue

                # Read header names directly from the PDF.
                header_row = table.rows[0]
                headers = {}

                for column_index, cell in enumerate(header_row.cells):
                    header_name = clean_cell(page, cell)
                    header_key = normalise_header(header_name)

                    if not header_key:
                        continue

                    if header_key in headers:
                        raise ValueError(
                            f"Duplicate header found: {header_name}"
                        )

                    headers[header_key] = {
                        "index": column_index,
                        "name": header_name,
                    }

                # Identify the required columns by their names,
                # not by fixed column positions.
                missing_headers = [
                    name
                    for name in REQUIRED_HEADERS
                    if name not in headers
                ]

                if missing_headers:
                    raise ValueError(
                        f"Missing required headers on page {page_number}: "
                        f"{missing_headers}"
                    )

                brand_col = headers["brand"]["index"]
                class_col = headers["class of train"]["index"]
                routes_col = headers["routes"]["index"]

                # Every other named column is an accessibility feature.
                feature_columns = [
                    item
                    for key, item in headers.items()
                    if key not in REQUIRED_HEADERS
                ]

                for row in table.rows[1:]:
                    cells = row.cells

                    brand = clean_cell(page, cells[brand_col])
                    train_class = clean_cell(page, cells[class_col])
                    routes = clean_cell(page, cells[routes_col])

                    if not brand or not train_class:
                        continue

                    operator_key = brand.casefold()

                    if operator_key not in OPERATOR_NAMES:
                        raise ValueError(
                            f"Unknown operator found: {brand}"
                        )

                    operator = OPERATOR_NAMES[operator_key]

                    features = []

                    for feature in feature_columns:
                        column_index = feature["index"]
                        feature_name = feature["name"]
                        value = clean_cell(page, cells[column_index])

                        features.append(
                            f"{feature_name}: {value}"
                        )

                    text = (
                        f"{brand} Class {train_class} operates on: "
                        f"{routes}. "
                        f"Accessibility information: "
                        + "; ".join(features)
                        + "."
                    )

                    passages.append(
                        make_passage(
                            DOC_ID,
                            len(passages) + 1,
                            section=f"{brand} Class {train_class}",
                            section_path=(
                                f"Fleet Accessibility Information > "
                                f"{brand} > Class {train_class}"
                            ),
                            page_start=page_number,
                            content_type="table_row",
                            train_class=train_class,
                            operators=[operator],
                            text=text,
                        )
                    )

    if not passages:
        raise ValueError(
            "No train rows were extracted from the fleet PDF."
        )

    return passages


def main() -> None:
    pdf_path = ROOT / load_documents()[DOC_ID]["file"]

    passages = parse(pdf_path)
    save_jsonl(passages)

    # Normalise Windows line endings to LF.
    output_path = ROOT / "data" / "chunks" / f"{DOC_ID}.jsonl"

    if output_path.exists():
        content = output_path.read_bytes()
        output_path.write_bytes(content.replace(b"\r\n", b"\n"))


if __name__ == "__main__":
    main()
