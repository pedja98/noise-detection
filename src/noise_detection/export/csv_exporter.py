import sys
import csv
from pathlib import Path

class CSVExporter:

    @staticmethod
    def export(headers, rows, output_path: Path | None = None):
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)

        if output_path is not None:
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with output_path.open("w", newline="") as out_file:
                file_writer = csv.writer(
                    out_file,
                    lineterminator="\n",
                )

                file_writer.writerow(headers)
                file_writer.writerows(rows)