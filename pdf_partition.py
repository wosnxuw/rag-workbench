"""Partition a PDF into structured elements with unstructured."""

import argparse
from pathlib import Path

from unstructured.partition.pdf import partition_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Partition a PDF file.")
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("extracted_data"))
    args = parser.parse_args()

    elements = partition_pdf(
        filename=str(args.file.expanduser().resolve()),
        extract_images_in_pdf=True,
        infer_table_structure=True,
        chunking_strategy="by_title",
        max_characters=4000,
        new_after_n_chars=3800,
        extract_image_block_output_dir=str(args.output_dir.expanduser().resolve()),
    )
    print(f"Extracted {len(elements)} elements.")


if __name__ == "__main__":
    main()
