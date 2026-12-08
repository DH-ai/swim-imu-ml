#!/usr/bin/env python3
"""Recover validated records and convert to CSV."""
import argparse
import json

from session_io import export_csv, new_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("output_csv")
    parser.add_argument("--manifest")
    parser.add_argument("--report", help="write inspection JSON to a new path")
    args = parser.parse_args()
    try:
        report = export_csv(args.recording, args.output_csv, args.manifest)
        if args.report:
            with new_output(args.report, encoding="utf-8") as file:
                json.dump(report, file, indent=2, allow_nan=False)
                file.write("\n")
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(2, f"decode: {error}\n")


if __name__ == "__main__":
    main()
