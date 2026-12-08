#!/usr/bin/env python3
"""Validate a timing manifest and append provenance-bearing interval labels."""
import argparse
import json

from session_io import export_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("manifest")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    try:
        report = export_csv(args.recording, args.output_csv, args.manifest)
    except (OSError, ValueError) as error:
        parser.exit(2, f"label: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
