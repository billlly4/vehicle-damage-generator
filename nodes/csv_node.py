import csv
import os


def make_csv_node():
    """
    Returns a LangGraph node that writes the final dataset CSV.
    Columns: image_name, claim, label
    """

    def node(state: dict) -> dict:
        valid_images = state["valid_images"]
        csv_path = state.get("csv_path", "output/dataset.csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        rows_written = 0
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image_name", "claim", "label"])
            writer.writeheader()
            for item in valid_images:
                writer.writerow({
                    "image_name": item["filename"],
                    "claim":      item["claim"],
                    "label":      "fake",
                })
                rows_written += 1

        print(f"\nCSV written: {csv_path} ({rows_written} rows)")
        return {
            "csv_path":        csv_path,
            "total_generated": rows_written,
            "status":          "done",
        }

    return node
