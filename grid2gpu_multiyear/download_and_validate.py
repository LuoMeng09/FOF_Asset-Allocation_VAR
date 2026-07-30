import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

LAT = 24.4539
LON = 54.3773
START_YEAR = 2014
END_YEAR = 2023
PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"

# 90% expected-cost design from the current Grid2GPU prototype
PV_MW = 6.464751838712621
BATT_MWH = 17.2979716393759
LOAD_IT_MW = 1.0
PUE = 1.25
LOAD_MW = LOAD_IT_MW * PUE
RTE = 0.85
ETA_C = math.sqrt(RTE)
ETA_D = math.sqrt(RTE)
BATT_DURATION_H = 4.0

OUT = Path("grid2gpu_multiyear/output")
OUT.mkdir(parents=True, exist_ok=True)


def download_pvgis() -> dict:
    params = {
        "lat": LAT,
        "lon": LON,
        "startyear": START_YEAR,
        "endyear": END_YEAR,
        "pvcalculation": 1,
        "peakpower": 1,
        "loss": 14,
        "pvtechchoice": "crystSi",
        "mountingplace": "free",
        "optimalinclination": 1,
        "raddatabase": "PVGIS-SARAH3",
        "outputformat": "json",
    }
    url = f"{PVGIS_URL}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": "Grid2GPU/1.0"})
    with urlopen(req, timeout=180) as resp:
        payload = resp.read()
    path = OUT / "abu_dhabi_pvgis_2014_2023.json"
    path.write_bytes(payload)
    return json.loads(payload.decode("utf-8"))


def dispatch_year(cf: np.ndarray) -> dict:
    power_mw = BATT_MWH / BATT_DURATION_H
    soc = 0.5 * BATT_MWH
    # Repeat the same year to approach a cyclic initial SOC.
    for _ in range(5):
        matched = grid = curtail = charge = discharge = 0.0
        for c in cf:
            pv = PV_MW * c
            direct = min(pv, LOAD_MW)
            surplus = max(pv - LOAD_MW, 0.0)
            deficit = max(LOAD_MW - pv, 0.0)

            charge_in = min(surplus, power_mw, max((BATT_MWH - soc) / ETA_C, 0.0))
            soc += charge_in * ETA_C
            charge += charge_in
            curtail += surplus - charge_in

            discharge_out = min(deficit, power_mw, max(soc * ETA_D, 0.0))
            soc -= discharge_out / ETA_D
            discharge += discharge_out
            grid += deficit - discharge_out
            matched += direct + discharge_out

        result = {
            "cfe": matched / (len(cf) * LOAD_MW),
            "grid_mwh": grid,
            "curtail_mwh": curtail,
            "charge_mwh": charge,
            "discharge_mwh": discharge,
            "ending_soc_mwh": soc,
        }
    return result


def main() -> None:
    raw = download_pvgis()
    rows = raw["outputs"]["hourly"]
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], format="%Y%m%d:%H%M")
    df["year"] = df["time"].dt.year
    df["P"] = pd.to_numeric(df["P"])
    df["capacity_factor"] = df["P"] / 1000.0

    expected_years = list(range(START_YEAR, END_YEAR + 1))
    actual_years = sorted(df["year"].unique().tolist())
    if actual_years != expected_years:
        raise RuntimeError(f"Unexpected years: {actual_years}")

    results = []
    for year, g in df.groupby("year"):
        if len(g) not in (8760, 8784):
            raise RuntimeError(f"Unexpected hour count for {year}: {len(g)}")
        r = dispatch_year(g["capacity_factor"].to_numpy(dtype=float))
        r.update({
            "year": int(year),
            "hours": int(len(g)),
            "pv_yield_kwh_per_kwp": float(g["P"].sum() / 1000.0),
            "mean_capacity_factor": float(g["capacity_factor"].mean()),
        })
        results.append(r)

    out = pd.DataFrame(results).sort_values("year")
    out.to_csv(OUT / "grid2gpu_multiyear_validation.csv", index=False)

    summary = {
        "years": expected_years,
        "design": {"pv_mw": PV_MW, "battery_mwh": BATT_MWH, "facility_load_mw": LOAD_MW},
        "cfe_mean": float(out["cfe"].mean()),
        "cfe_min": float(out["cfe"].min()),
        "cfe_max": float(out["cfe"].max()),
        "cfe_std": float(out["cfe"].std(ddof=1)),
        "years_meeting_90pct": int((out["cfe"] >= 0.90).sum()),
        "probability_meeting_90pct": float((out["cfe"] >= 0.90).mean()),
        "worst_year": int(out.loc[out["cfe"].idxmin(), "year"]),
        "best_year": int(out.loc[out["cfe"].idxmax(), "year"]),
    }
    (OUT / "grid2gpu_multiyear_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
