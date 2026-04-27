"""Rename XML files in a directory to sequential numeric names."""

import argparse
import shutil
from pathlib import Path


def rename_xml_files(directory: Path) -> tuple[int, int]:
    dir_path = directory.expanduser().resolve()
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory does not exist: {dir_path}")
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {dir_path}")

    xml_files = sorted(
        [path for path in dir_path.glob("*.xml") if path.is_file()],
        key=lambda path: path.name.lower(),
    )
    if not xml_files:
        print(f"No XML files found in {dir_path}")
        return 0, 0

    temp_dir = dir_path / ".temp_rename"
    temp_dir.mkdir(exist_ok=True)
    try:
        temp_files = []
        for original_file in xml_files:
            temp_file = temp_dir / original_file.name
            shutil.move(str(original_file), str(temp_file))
            temp_files.append(temp_file)

        success_count = 0
        skipped_count = 0
        for index, temp_file in enumerate(temp_files):
            new_path = dir_path / f"{index}.xml"
            if new_path.exists():
                print(f"Skipped {temp_file.name}: target exists: {new_path.name}")
                skipped_count += 1
                continue
            shutil.move(str(temp_file), str(new_path))
            print(f"Renamed {temp_file.name} -> {new_path.name}")
            success_count += 1
        return success_count, skipped_count
    finally:
        if temp_dir.exists():
            for leftover in temp_dir.glob("*"):
                shutil.move(str(leftover), str(dir_path / leftover.name))
            temp_dir.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description="Rename XML files to 0.xml, 1.xml, ...")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()

    success, skipped = rename_xml_files(args.directory)
    print(f"Done. Renamed: {success}, skipped: {skipped}")


if __name__ == "__main__":
    main()
