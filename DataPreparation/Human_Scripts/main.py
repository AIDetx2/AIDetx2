"""Main script for processing text files and creating blocks.

This module provides the command-line interface for creating text blocks
from historical text datasets.
"""

import argparse
from typing import List, Optional

from .block_creator import BlockCreator
from .block_sorter import BlockSorter


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process text files, create blocks, and sort them into datasets."
    )

    parser.add_argument(
        "--folder",
        "-f",
        required=True,
        help="Path to the folder containing the texts.",
    )

    parser.add_argument(
        "--metadata_csv",
        "-m",
        required=True,
        help="Path to the metadata CSV file.",
    )

    parser.add_argument(
        "--centuries",
        "-c",
        type=int,
        nargs="+",
        help="List of centuries to include (e.g., 15 16 17).",
    )
    parser.add_argument(
        "--block_size",
        "-b",
        type=int,
        required=True,
        help="Size of each block for splitting the concatenated text.",
    )
    parser.add_argument(
        "--blocks_output_path",
        "-bo",
        required=True,
        help="Path to store the created blocks.",
    )
    parser.add_argument(
        "--output_csv_path",
        "-csv",
        required=True,
        help="Path to store the metadata CSV.",
    )

    args = parser.parse_args()

    print("Starting Block Creation...", flush=True)
    if args.centuries is None:
        print(
            "No centuries specified, assuming folder has decades folders inside.",
            flush=True,
        )
        creator = BlockCreator(
            folder_path=args.folder,
            metadata_csv=args.metadata_csv,
            block_size=args.block_size,
            output_csv_path=args.output_csv_path,
            blocks_folder=args.blocks_output_path
        )
    else:
        print(f"Centuries: {args.centuries} to be used.", flush=True)
        creator = BlockCreator(
            folder_path=args.folder,
            metadata_csv=args.metadata_csv,
            selected_centuries=args.centuries,
            block_size=args.block_size,
            output_csv_path=args.output_csv_path,
            blocks_folder=args.blocks_output_path
        )
    creator.run()
    print("Blocks created")

    # print("\nSorting Blocks into Datasets...", flush=True)
    # sorter = BlockSorter(args.blocks_output_path, args.output_csv_path)
    # sorter.run()

    # print("\nProcessing complete! Blocks are created and sorted into train, validation, and test sets.", flush=True)


if __name__ == "__main__":
    main()
