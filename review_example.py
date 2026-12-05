"""Replay the seven-contingency comparison for one recorded protection setting."""
import csv
from pathlib import Path
from statistics import mean


def main():
    data = Path(__file__).resolve().parent / "data" / "ieee57-line3.csv"
    with data.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    outages = {row["subsequent_outage"] for row in rows}
    settings = {(row["relay_setting_1"], row["relay_setting_2"]) for row in rows}
    if len(rows) != 7 or len(outages) != 7 or len(settings) != 1:
        raise ValueError("Expected seven distinct continuations at one shared setting.")

    differences = [
        float(row["keep_topology_unserved_MW"]) - float(row["open_32_unserved_MW"])
        for row in rows
    ]
    additional_loss = mean(differences)
    allowance = 50.0
    print(f"Mean additional unserved load at the tested setting: {additional_loss:.2f} MW")
    if additional_loss > allowance:
        print(f"Keeping the topology exceeds the {allowance:.0f} MW allowance at this setting.")
    else:
        print("This setting alone does not establish a breach over the full domain.")


if __name__ == "__main__":
    main()
