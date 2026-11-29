"""
Boise / Idaho Power (IPCO) 2024 hourly energy-system screening model.

Input:
  IPCO.xlsx (EIA-930 balancing-authority workbook), sheet "Published Hourly Data"

Install:
  pip install pandas numpy matplotlib openpyxl

Run:
  python boise_energy_model.py --input IPCO.xlsx --output results

Important:
  * The EIA-930 IPCO balancing authority is NOT Boise city alone.
  * IPCO reports local time as Pacific; UTC timestamps are retained to preserve DST.
  * 2024 contains 8,784 hourly intervals because the local clock repeats an hour
    during the fall daylight-saving transition.
  * Existing IPCO hourly solar and wind outputs are used as normalized profile
    shapes, not as a measured plant capacity factor or a Boise weather simulation.
  * Added resource capacities and costs are transparent screening assumptions.
  * This is an energy/import-displacement screen, not a full capacity-expansion,
    transmission, market-price, or loss-of-load-probability model.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SOLAR_MW = 500.0
WIND_MW = 250.0
NUCLEAR_MW = 250.0
BATTERY_POWER_MW = 100.0
BATTERY_ENERGY_MWH = 400.0
BATTERY_RTE = 0.85
BATTERY_INITIAL_SOC_FRAC = 0.50
LCOE = {"solar": 31.0, "wind_idaho": 53.0, "smr": 139.0}  # $/MWh, 2024$
BATTERY_FIXED_COST_KW_MONTH = 17.0  # $/kW-month, Idaho Power 4-hour battery

def battery_dispatch(generation, import_need):
    soc = BATTERY_ENERGY_MWH * BATTERY_INITIAL_SOC_FRAC
    charge = np.zeros(len(generation)); discharge = np.zeros(len(generation))
    curtail = np.zeros(len(generation)); remaining = np.zeros(len(generation))
    eta = np.sqrt(BATTERY_RTE)
    for i, (g, need) in enumerate(zip(generation, import_need)):
        surplus = max(0.0, g - need)
        deficit = max(0.0, need - g)
        c = min(BATTERY_POWER_MW, surplus, BATTERY_ENERGY_MWH - soc)
        soc += c * eta
        out = min(BATTERY_POWER_MW, deficit, soc * eta)
        soc -= out / eta
        charge[i] = c; discharge[i] = out
        remaining[i] = max(0.0, deficit - out)
        curtail[i] = max(0.0, surplus - c)
    return charge, discharge, curtail, remaining

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="IPCO.xlsx")
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(args.input, sheet_name="Published Hourly Data")
    df["Local date"] = pd.to_datetime(df["Local date"], errors="coerce")
    df["UTC time"] = pd.to_datetime(df["UTC time"], errors="coerce")
    d = df[(df["BA"] == "IPCO") & (df["Local date"].dt.year == 2024)].copy()
    d = d.sort_values("UTC time").reset_index(drop=True)
    cols = ["Demand","Net generation","Total interchange","NG: NG","NG: WAT",
            "NG: SUN","NG: WND","CO2 Emissions Generated",
            "CO2 Emissions Imported","CO2 Emissions Consumed"]
    d[cols] = d[cols].apply(pd.to_numeric, errors="coerce")
    d = d.dropna(subset=["UTC time"] + cols).reset_index(drop=True)
    if len(d) not in (8760,8784):
        raise ValueError(f"Unexpected 2024 interval count: {len(d)}")
    imports = np.maximum(0.0, -d["Total interchange"].to_numpy())
    intensity = np.divide(d["CO2 Emissions Imported"].to_numpy(), imports,
                          out=np.zeros(len(d)), where=imports > 0)
    solar = SOLAR_MW * (d["NG: SUN"].to_numpy() / d["NG: SUN"].max())
    wind = WIND_MW * (d["NG: WND"].to_numpy() / d["NG: WND"].max())
    nuclear = np.full(len(d), NUCLEAR_MW * 0.94)
    combined = solar + wind

    def evaluate(name, gen, cost, use_battery=False):
        if use_battery:
            ch, dis, curt, rem = battery_dispatch(gen, imports)
            delivered = np.minimum(gen, imports) + dis
            batt_cost = BATTERY_POWER_MW*1000*BATTERY_FIXED_COST_KW_MONTH*12
        else:
            delivered = np.minimum(gen, imports)
            rem = np.maximum(0, imports-gen)
            curt = np.maximum(0, gen-imports)
            ch = np.zeros(len(d)); dis = np.zeros(len(d)); batt_cost = 0
        displaced = imports-rem
        return {"Scenario":name, "Added generation (MWh)":gen.sum(),
                "Generation delivered against imports (MWh)":delivered.sum(),
                "Remaining net imports (MWh)":rem.sum(),
                "Imports displaced (%)":100*displaced.sum()/imports.sum(),
                "Avoided imported CO2 (tonnes)":(displaced*intensity).sum(),
                "Annualized resource cost ($)":gen.sum()*cost+batt_cost,
                "Curtailment (MWh)":curt.sum(),
                "Battery charge (MWh)":ch.sum(),"Battery discharge (MWh)":dis.sum()}
    solar_cost = solar.sum()*LCOE["solar"]
    wind_cost = wind.sum()*LCOE["wind_idaho"]
    weighted_cost = (solar_cost+wind_cost)/(solar.sum()+wind.sum())
    results = pd.DataFrame([
        evaluate("Solar 500 MW + Idaho wind 250 MW",combined,weighted_cost),
        evaluate("Solar + wind + 100 MW/400 MWh battery",combined,weighted_cost,True),
        evaluate("SMR nuclear 250 MW (94% capacity factor)",nuclear,LCOE["smr"])
    ])
    baseline = pd.DataFrame([{
        "Hours":len(d),"Annual demand (MWh)":d["Demand"].sum(),
        "Average demand (MW)":d["Demand"].mean(),"Peak demand (MW)":d["Demand"].max(),
        "Annual net imports (MWh)":max(0,-d["Total interchange"].sum()),
        "Natural gas generation (MWh)":d["NG: NG"].sum(),
        "Hydro generation (MWh)":d["NG: WAT"].sum(),
        "Solar generation (MWh)":d["NG: SUN"].sum(),
        "Wind generation (MWh)":d["NG: WND"].sum(),
        "Generated CO2 (tonnes)":d["CO2 Emissions Generated"].sum(),
        "Imported CO2 (tonnes)":d["CO2 Emissions Imported"].sum(),
        "Consumed CO2 (tonnes)":d["CO2 Emissions Consumed"].sum()
    }])
    baseline.to_csv(out/"baseline_2024_summary.csv",index=False)
    results.to_csv(out/"scenario_comparison.csv",index=False)
    d.to_csv(out/"filtered_ipco_2024.csv",index=False)
    print("\nBASELINE\n",baseline.to_string(index=False))
    print("\nSCENARIOS\n",results.to_string(index=False))
if __name__ == "__main__":
    main()
