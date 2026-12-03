"""Build data/mielke2019/*.csv from the files deposited on Mendeley Data.

Mielke, Crockford & Wittig (2021) Data for: Snake alarm calls as a public good in sooty
mangabeys. Mendeley Data, V1, doi:10.17632/2c62k4xgsb.1 (licence CC BY 4.0).

Usage (paths to the two downloaded files, then the output folder):

    python dev/mielke2019_tidy.py "Caller ID.csv" "Call Duration.csv" data/mielke2019

The values are copied unchanged; only the column names are made consistent, the date
is written as ISO 8601 and a ``source`` column is added.
"""
import sys
from pathlib import Path

import pandas as pd

DOI = "doi:10.17632/2c62k4xgsb.1"
PAPER = "Mielke, Crockford & Wittig 2019 Anim Behav 158:201-209"

DETECTIONS = {
    "Experiment": "trial", "Focal": "individual", "Arrival": "arrival_s",
    "Leaving": "leaving_s", "See.Snake": "saw_snake", "Calls": "called",
    "First.Call": "first_call_s", "Last.Call": "last_call_s", "Number.Calls": "n_calls",
    "Monitoring": "monitored", "Monitoring.Start": "monitoring_start_s",
    "Monitoring.End": "monitoring_end_s", "Call.duration": "call_duration_s",
    "Monitoring.duration": "monitoring_duration_s", "Date": "date", "sex": "sex",
    "age": "age_years", "age.class": "age_class", "rank": "rank", "max.dsi": "max_dsi",
    "kin.present": "kin_present", "IDs.present.start": "audience",
    "order.arrival": "order_arrival", "coarrival": "coarrival",
    "previous.call.30sec": "call_heard_30s", "exp.duration": "trial_duration_s",
}
CALLERS = {
    "Experiment": "trial", "Focal": "individual", "Arrival": "arrival_s",
    "Departure": "leaving_s", "First.Call": "first_call_s", "Last.Call": "last_call_s",
    "Number.Calls": "n_calls", "Call.duration": "call_duration_s",
    "Monitoring.duration": "monitoring_duration_s", "Date": "date", "sex": "sex",
    "age": "age_years", "age.class": "age_class", "rank": "rank", "max.dsi": "max_dsi",
    "kin.present": "kin_present", "IDs.present.call": "audience_at_call",
    "order.arrival": "order_arrival", "coarrival": "coarrival", "delay": "delay_s",
    "call.previous.30sec": "call_heard_30s",
}


def tidy(path, names, file_label):
    df = pd.read_csv(path)
    if list(df.columns) != list(names):
        raise ValueError(f"unexpected columns in {path}: {list(df.columns)}")
    df = df.rename(columns=names)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    df = df.sort_values(["trial", "arrival_s", "individual"], kind="stable")
    df["source"] = (f"{PAPER}; raw data deposited on Mendeley Data, {DOI}, "
                    f"file '{file_label}' (CC BY 4.0), values unchanged")
    return df


def main(caller_id, call_duration, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tidy(caller_id, DETECTIONS, "Caller ID.csv").to_csv(out / "detections.csv", index=False)
    tidy(call_duration, CALLERS, "Call Duration.csv").to_csv(out / "callers.csv", index=False)
    print("written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
