"""Download the open datasets used in the book into this folder.

The CSV files the book was run with are already in the repo, so you only need this script to refresh them.
Newer downloads can differ a little from the book (agencies revise their numbers, and new data arrives).

    python get_data.py            # everything
    python get_data.py energy     # only one group

Sources and licenses are listed in DATASETS.md.
"""
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
END = "2025-12-31"          # the book uses data up to the end of 2025


def get(url, tries=4):
    """Download with curl (on macOS, Linux and Windows 10+). FRED's CSV endpoint stalls some
    Python HTTP clients, and curl brings its own certificates on every system."""
    for attempt in range(tries):
        r = subprocess.run(["curl", "-sSfL", "--max-time", "300", url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        if attempt == tries - 1:
            raise RuntimeError(f"download failed: {url}\n{r.stderr.decode()}")
        print("  retrying after:", r.stderr.decode().strip())
        time.sleep(20)


def fred(series, start):
    """FRED series (US government data) as one DataFrame with a 'date' index."""
    frames = []
    for name, sid in series.items():
        df = pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")),
                         parse_dates=["observation_date"], index_col="observation_date")
        frames.append(df[sid].rename(name))
    out = pd.concat(frames, axis=1, sort=True).loc[start:END]
    out.index.name = "date"
    return out


def energy_prices():
    df = fred({"brent": "DCOILBRENTEU", "wti": "DCOILWTICO", "natural_gas": "DHHNGSP",
               "heating_oil": "DHOILNYH"}, "2010-01-01")
    df.to_csv(HERE / "energy_prices_daily.csv")


def macro():
    fred({"industrial_production": "INDPRO"}, "2000-01-01").to_csv(HERE / "industrial_production_monthly.csv")
    fred({"gdp_growth": "A191RL1Q225SBEA"}, "2000-01-01").to_csv(HERE / "gdp_growth_quarterly.csv")


def retail():
    # Census Monthly Retail Trade Survey, not seasonally adjusted, million USD.
    # total_retail is retail trade (NAICS 44-45), which the categories below are part of.
    df = fred({"total_retail": "MRTSSM44000USN",
               "motor_vehicles": "MRTSSM441USN", "food_beverage_stores": "MRTSSM445USN",
               "general_merchandise": "MRTSSM452USN", "nonstore_online": "MRTSSM4541USN",
               "gasoline_stations": "MRTSSM447USN",
               "clothing": "MRTSSM448USN", "building_materials": "MRTSSM444USN",
               "health_personal_care": "MRTSSM446USN"}, "1992-01-01")
    df.to_csv(HERE / "retail_sales_monthly.csv")


def air_quality():
    # UCI Air Quality: hourly sensor readings from an Italian city, 2004-2005 (CC BY 4.0).
    # Kept as published: ';' separated, ',' decimals, -200 means a missing value.
    z = zipfile.ZipFile(io.BytesIO(get("https://archive.ics.uci.edu/static/public/360/air+quality.zip")))
    (HERE / "AirQualityUCI.csv").write_bytes(z.read("AirQualityUCI.csv"))


def energy():
    # Energy-Charts (Fraunhofer ISE), CC BY 4.0: Finland's electricity load in MW.
    # The API allows about 2 requests a minute, so this takes a few minutes.
    rows = []
    for year in range(2019, 2026):
        url = (f"https://api.energy-charts.info/public_power?country=fi"
               f"&start={year}-01-01T00:00Z&end={year + 1}-01-01T00:00Z")
        for attempt in range(5):
            try:
                d = json.loads(get(url))
                break
            except Exception as e:  # rate limit: wait and retry
                print("retry", year, e)
                time.sleep(60)
        load = next(p for p in d["production_types"] if p["name"] == "Load")
        rows.append(pd.DataFrame({"timestamp_utc": pd.to_datetime(d["unix_seconds"], unit="s", utc=True),
                                  "load_mw": load["data"]}))
        print("energy", year, len(rows[-1]), "rows")
        time.sleep(35)
    df = pd.concat(rows).drop_duplicates("timestamp_utc").set_index("timestamp_utc").sort_index()
    df = df.loc[:"2025-12-31 23:59:59+00:00"]
    df.to_csv(HERE / "fi_electricity_load.csv")


def co2():
    # NOAA Global Monitoring Laboratory: weekly mean CO2 at Mauna Loa, ppm. Kept as published: '#' comment
    # lines at the top, -999.99 means a missing week.
    (HERE / "co2_weekly_mlo.csv").write_bytes(
        get("https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_weekly_mlo.csv"))


def bikes():
    # UCI Bike Sharing (Capital Bikeshare, Washington D.C., 2011-2012), CC BY 4.0: daily and hourly rentals.
    z = zipfile.ZipFile(io.BytesIO(get("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip")))
    (HERE / "bike_sharing_daily.csv").write_bytes(z.read("day.csv"))
    (HERE / "bike_sharing_hourly.csv").write_bytes(z.read("hour.csv"))


def air_travel():
    # US Bureau of Transportation Statistics via FRED: air revenue passenger-miles (thousands), not adjusted
    fred({"passenger_miles": "AIRRPMTSI"}, "2000-01-01").to_csv(HERE / "air_passenger_miles_monthly.csv")


def energy_charts(country, start="2019-01-01", end="2026-01-01"):
    url = (f"https://api.energy-charts.info/public_power?country={country}"
           f"&start={start}T00:00Z&end={end}T00:00Z")
    for attempt in range(6):
        try:
            d = json.loads(get(url))
            if "production_types" in d:
                break
        except Exception as e:
            print("retry", country, e)
        time.sleep(60)
    idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
    return pd.DataFrame({p["name"]: p["data"] for p in d["production_types"]}, index=idx)


GENERATION = ["Nuclear", "Hydro Run-of-River", "Hydro water reservoir", "Wind onshore", "Solar", "Biomass",
              "Waste", "Fossil gas", "Fossil hard coal", "Fossil peat", "Fossil oil", "Others",
              "Other renewables"]


def fi_generation():
    # Energy-Charts (Fraunhofer ISE), CC BY 4.0: Finland's public net electricity generation by source,
    # monthly mean in MW (hourly 2019-2023, 15-minute 2024-2025 data, averaged per month in Finnish time)
    df = energy_charts("fi").tz_convert("Europe/Helsinki")
    df = df[[c for c in GENERATION if c in df.columns]].loc[:"2025-12-31"]
    monthly = df.resample("MS").mean().round(1)
    monthly.index = monthly.index.tz_localize(None)
    monthly.index.name = "month"
    monthly.to_csv(HERE / "fi_generation_monthly.csv")


COUNTRIES = {"fi": "Finland", "se": "Sweden", "no": "Norway", "de": "Germany", "nl": "Netherlands",
             "pl": "Poland", "fr": "France", "es": "Spain", "it": "Italy"}


def europe_load():
    # Energy-Charts (Fraunhofer ISE), CC BY 4.0: daily mean electricity load in MW for nine countries
    # (UTC days). One request per country, slowly, because of the API's rate limit.
    cols = {}
    for code, name in COUNTRIES.items():
        df = energy_charts(code)
        cols[name] = df["Load"].resample("D").mean()
        print("europe_load", name, len(df), "rows")
        time.sleep(35)
    out = pd.DataFrame(cols).loc[:"2025-12-31"].round(1)
    out.index = out.index.tz_localize(None)
    out.index.name = "date"
    out.to_csv(HERE / "europe_load_daily.csv")


def gas_ecommerce():
    # US Energy Information Administration via FRED: natural gas consumption (billion cubic feet, monthly,
    # not seasonally adjusted); US Census Bureau via FRED: e-commerce retail sales (million USD, quarterly,
    # not seasonally adjusted)
    fred({"gas_consumption": "NATURALGAS"}, "2000-01-01").to_csv(HERE / "natural_gas_consumption_monthly.csv")
    fred({"ecommerce_sales": "ECOMNSA"}, "1999-10-01").to_csv(HERE / "ecommerce_sales_quarterly.csv")


def helsinki_temperature():
    # Open-Meteo historical weather API (ERA5 reanalysis), CC BY 4.0, "Weather data by Open-Meteo.com":
    # daily mean air temperature at 2 m in Helsinki, 1940-2025, in Finnish local days
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=60.1699&longitude=24.9384"
           "&start_date=1940-01-01&end_date=2025-12-31&daily=temperature_2m_mean"
           "&timezone=Europe%2FHelsinki")
    d = json.loads(get(url))["daily"]
    df = pd.DataFrame({"date": d["time"], "temperature": d["temperature_2m_mean"]})
    df.to_csv(HERE / "helsinki_temperature_daily.csv", index=False)



def finland_temperature_hourly():
    # Open-Meteo historical weather API (ERA5 reanalysis), CC BY 4.0, "Weather data by Open-Meteo.com":
    # hourly air temperature at 2 m in Helsinki, Tampere and Oulu (south, middle and north of Finland), in UTC,
    # for the years of the Finnish load data
    places = {"helsinki": (60.1699, 24.9384), "tampere": (61.4978, 23.7610), "oulu": (65.0121, 25.4651)}
    df = None
    for name, (lat, lon) in places.items():
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
               "&start_date=2019-01-01&end_date=2025-12-31&hourly=temperature_2m&timezone=GMT")
        h = json.loads(get(url))["hourly"]
        part = pd.DataFrame({"timestamp_utc": pd.to_datetime(h["time"]), name: h["temperature_2m"]})
        df = part if df is None else df.merge(part, on="timestamp_utc")
    df.to_csv(HERE / "finland_temperature_hourly.csv", index=False)

def finland_temperature_forecast():
    # Open-Meteo Previous Runs API, CC BY 4.0, "Weather data by Open-Meteo.com": the temperature at 2 m that the
    # weather models forecast 24 hours before each hour ("temperature_2m_previous_day1"), for the same three cities
    # as finland_temperature_hourly, in UTC. Archived from 19 January 2024 13:00 UTC; earlier hours are empty.
    places = {"helsinki": (60.1699, 24.9384), "tampere": (61.4978, 23.7610), "oulu": (65.0121, 25.4651)}
    df = None
    for name, (lat, lon) in places.items():
        url = (f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
               "&start_date=2024-01-01&end_date=2025-12-31&hourly=temperature_2m_previous_day1&timezone=GMT")
        h = json.loads(get(url))["hourly"]
        part = pd.DataFrame({"timestamp_utc": pd.to_datetime(h["time"]),
                             name: h["temperature_2m_previous_day1"]})
        df = part if df is None else df.merge(part, on="timestamp_utc")
    df.dropna().to_csv(HERE / "finland_temperature_forecast.csv", index=False)
    print("finland_temperature_forecast", len(df.dropna()), "hours")


def arima_data():
    # Board of Governors of the Federal Reserve System via FRED: industrial production, electric and gas
    # utilities (2017 = 100), monthly, not seasonally adjusted
    fred({"utilities_production": "IPG2211A2N"}, "1972-01-01").to_csv(HERE / "utilities_production_monthly.csv")
    # Our World in Data (Global Carbon Budget), CC BY 4.0: world CO2 emissions from fossil fuels and
    # industry, million tonnes per year
    owid = pd.read_csv(io.BytesIO(get("https://nyc3.digitaloceanspaces.com/owid-public/data/co2/owid-co2-data.csv")),
                       usecols=["country", "year", "co2"])
    world = owid[(owid["country"] == "World") & (owid["year"] >= 1950)].dropna()
    world[["year", "co2"]].rename(columns={"co2": "co2_mt"}).to_csv(HERE / "world_co2_emissions.csv", index=False)


FRESHRETAILNET = {  # file: start of the sha256 (Hugging Face LFS object id, checked 16 Nov 2026)
    "train.parquet": "6706832db892",
    "eval.parquet": "1b1188406642",
}


def freshretailnet():
    # FreshRetailNet-50K (Dingdong-Inc, Hugging Face), CC BY 4.0: 50,000 store-product series of daily and hourly
    # sales of fresh products, 90 days (train) + 7 days (eval), with stock-out hours, discounts, holidays and
    # weather. About 115 MB, so it is downloaded into data/freshretailnet/ and not stored in git.
    import hashlib
    folder = HERE / "freshretailnet"
    folder.mkdir(exist_ok=True)
    for name, sha in FRESHRETAILNET.items():
        data = get(f"https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/{name}")
        digest = hashlib.sha256(data).hexdigest()
        if not digest.startswith(sha):
            raise RuntimeError(f"{name}: unexpected checksum {digest[:12]} (the dataset may have changed)")
        (folder / name).write_bytes(data)
        print("freshretailnet", name, len(data) // 1_000_000, "MB")


CMAPSS_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"


def cmapss():
    # NASA C-MAPSS turbofan engine degradation data (Saxena et al., PHM08), simulated run-to-failure sensor data of
    # a fleet of jet engines. NASA Open Data Portal, public access (the portal lists no license). The zip is about
    # 12 MB and is not stored in git: its train/test/RUL text files are unpacked into data/cmapss/.
    import hashlib
    data = get("https://data.nasa.gov/docs/legacy/CMAPSSData.zip")
    digest = hashlib.sha256(data).hexdigest()
    if digest != CMAPSS_SHA256:
        raise RuntimeError(f"CMAPSSData.zip: unexpected checksum {digest[:12]} (the dataset may have changed)")
    folder = HERE / "cmapss"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.endswith(".txt"):
                (folder / name).write_bytes(z.read(name))
                print("cmapss", name)


NAB = "https://raw.githubusercontent.com/numenta/NAB/master"


def nab():
    # Numenta Anomaly Benchmark (MIT license): two real series with known causes and their labeled anomaly windows.
    # Machine temperature: an internal component of a large industrial machine, every 5 minutes, Dec 2013 - Feb 2014.
    # NYC taxi: taxi passengers in New York per 30 minutes, Jul 2014 - Jan 2015 (raw data from the NYC TLC).
    labels = json.loads(get(f"{NAB}/labels/combined_windows.json"))
    windows = {}
    for name, out in [("machine_temperature_system_failure", "nab_machine_temperature.csv"),
                      ("nyc_taxi", "nab_nyc_taxi.csv")]:
        (HERE / out).write_bytes(get(f"{NAB}/data/realKnownCause/{name}.csv"))
        windows[out] = labels[f"realKnownCause/{name}.csv"]
        print("nab", out)
    (HERE / "nab_labels.json").write_text(json.dumps(windows, indent=1) + "\n")


SKAB = "https://raw.githubusercontent.com/waico/SKAB/master/data"


def skab():
    # SKAB, Skoltech Anomaly Benchmark (GPL-3.0): a water pump test bench, 8 sensors every second, with labeled
    # anomalies (valve closures and other faults). GPL-3.0, so it is downloaded into data/skab/ and not stored in git.
    folder = HERE / "skab"
    for group, count in [("anomaly-free", None), ("valve1", 16), ("valve2", 4), ("other", 14)]:
        names = ["anomaly-free.csv"] if count is None else [f"{i}.csv" for i in range(count)]
        if group == "other":
            names = [f"{i}.csv" for i in range(1, count + 1)]
        (folder / group).mkdir(parents=True, exist_ok=True)
        for name in names:
            (folder / group / name).write_bytes(get(f"{SKAB}/{group}/{name}"))
        print("skab", group, len(names), "files")


CARPARTS_MD5 = "7b104f4549c0b10ad22299304d5fee63"


def carparts():
    # Monthly sales of 2,674 car parts, January 1998 - March 2002, from Hyndman et al., "Forecasting with Exponential
    # Smoothing" (2008), R package expsmooth (GPL >= 2). We use the copy in the Monash Time Series Forecasting
    # Repository (Zenodo record 4656022, CC BY 4.0), with "?" for the months that are missing. Not stored in git: it is
    # unpacked into data/carparts/car_parts_monthly.csv, one column per part, empty cells for missing months.
    import hashlib
    data = get("https://zenodo.org/api/records/4656022/files/car_parts_dataset_with_missing_values.zip/content")
    digest = hashlib.md5(data).hexdigest()
    if digest != CARPARTS_MD5:
        raise RuntimeError(f"car parts zip: unexpected checksum {digest[:12]} (the dataset may have changed)")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text = z.read("car_parts_dataset_with_missing_values.tsf").decode()
    parts = {}
    for line in text.splitlines():
        if line.startswith("T"):
            name, start, values = line.split(":")
            parts[name] = [None if v == "?" else int(float(v)) for v in values.split(",")]
    months = pd.date_range("1998-01-01", periods=len(next(iter(parts.values()))), freq="MS")
    table = pd.DataFrame(parts, index=months).astype("Int64")
    table.index.name = "month"
    folder = HERE / "carparts"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "car_parts_monthly.csv")
    print("carparts", table.shape[1], "parts,", table.shape[0], "months")


def germany_power():
    # Energy-Charts (Fraunhofer ISE), CC BY 4.0: Germany's electricity load and solar generation (hourly means of the
    # 15-minute values, MW, UTC) and the installed solar capacity at the end of each month (GW, "Solar DC").
    rows = []
    for year in range(2019, 2026):
        df = energy_charts("de", f"{year}-01-01", f"{year + 1}-01-01")
        rows.append(df[["Load", "Solar"]])
        print("germany_power", year, len(df), "rows")
        time.sleep(35)
    df = pd.concat(rows)
    df = df[~df.index.duplicated()].resample("h").mean().loc[:"2025-12-31 23:00"].round(1)
    df.index = df.index.tz_localize(None)
    df.index.name = "timestamp_utc"
    df.columns = ["load_mw", "solar_mw"]
    df.to_csv(HERE / "germany_power.csv")
    d = json.loads(get("https://api.energy-charts.info/installed_power?country=de&time_step=monthly"
                       "&installation_decommission=false"))
    solar = next(p for p in d["production_types"] if p["name"] == "Solar DC")["data"]
    cap = pd.DataFrame({"month": pd.to_datetime(d["time"], format="%m.%Y"), "solar_gw": solar})
    cap[(cap["month"] >= "2018-01-01") & (cap["month"] <= "2025-12-01")].to_csv(
        HERE / "germany_solar_capacity.csv", index=False)


# Eight cities spread over Germany, north to south
GERMAN_CITIES = {"hamburg": (53.55, 9.99), "berlin": (52.52, 13.40), "hanover": (52.37, 9.74),
                 "leipzig": (51.34, 12.37), "cologne": (50.94, 6.96), "frankfurt": (50.11, 8.68),
                 "stuttgart": (48.78, 9.18), "munich": (48.14, 11.58)}


def germany_weather():
    # Open-Meteo, CC BY 4.0, "Weather data by Open-Meteo.com", hourly, UTC, for the eight cities above:
    # 1) historical weather (ERA5 reanalysis), 2019-2025: temperature at 2 m (C) and shortwave solar radiation
    #    (W/m2, mean of the hour before the timestamp);
    # 2) Previous Runs API, 2024-2025: the same two variables as forecast 24 hours ("_previous_day1") and 48 hours
    #    ("_previous_day2") before each hour. Archived from mid-January 2024; earlier hours are empty.
    def fetch(url, names):
        out = None
        for city, (lat, lon) in GERMAN_CITIES.items():
            h = json.loads(get(url.format(lat=lat, lon=lon)))["hourly"]
            part = pd.DataFrame({"timestamp_utc": pd.to_datetime(h["time"])})
            for var, short in names.items():
                part[f"{short}_{city}"] = h[var]
            out = part if out is None else out.merge(part, on="timestamp_utc")
            time.sleep(2)
        return out
    actual = fetch("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                   "&start_date=2019-01-01&end_date=2025-12-31&hourly=temperature_2m,shortwave_radiation"
                   "&timezone=GMT", {"temperature_2m": "temp", "shortwave_radiation": "rad"})
    actual.to_csv(HERE / "germany_weather.csv", index=False)
    names = {f"{v}_previous_day{d}": f"{s}{d}" for d in (1, 2)
             for v, s in (("temperature_2m", "temp"), ("shortwave_radiation", "rad"))}
    fc = fetch("https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
               "&start_date=2024-01-01&end_date=2025-12-31&hourly=" + ",".join(names) + "&timezone=GMT", names)
    fc.dropna().to_csv(HERE / "germany_weather_forecast.csv", index=False)
    print("germany_weather", len(actual), "hours,", len(fc.dropna()), "forecast hours")


def germany_published_forecast():
    # Energy-Charts (Fraunhofer ISE), CC BY 4.0: the published day-ahead forecasts of Germany's load and solar
    # generation (hourly means of the 15-minute values, MW, UTC), 2024-2025, to compare our forecasts with.
    cols = {}
    for kind in ["load", "solar"]:
        parts = []
        for year in (2024, 2025):
            url = (f"https://api.energy-charts.info/public_power_forecast?country=de&production_type={kind}"
                   f"&forecast_type=day-ahead&start={year}-01-01T00:00Z&end={year + 1}-01-01T00:00Z")
            for attempt in range(6):
                try:
                    d = json.loads(get(url))
                    if "forecast_values" in d:
                        break
                except Exception as e:
                    print("retry", kind, year, e)
                time.sleep(60)
            parts.append(pd.Series(d["forecast_values"], dtype=float,
                                   index=pd.to_datetime(d["unix_seconds"], unit="s")))
            time.sleep(35)
        s = pd.concat(parts)
        cols[f"{kind}_forecast_mw"] = s[~s.index.duplicated()].resample("h").mean()
    df = pd.DataFrame(cols).loc["2024-01-01":"2025-12-31 23:00"].round(1)
    df.index.name = "timestamp_utc"
    df.to_csv(HERE / "germany_published_forecast.csv")
    print("germany_published_forecast", len(df), "hours,", df.isna().sum().to_dict(), "missing")


GROUPS = {"energy_prices": energy_prices, "macro": macro, "retail": retail,
          "air_quality": air_quality, "energy": energy,                      # Chapter 1
          "co2": co2, "bikes": bikes, "air_travel": air_travel,              # Chapter 2
          "fi_generation": fi_generation, "europe_load": europe_load,
          "gas_ecommerce": gas_ecommerce, "helsinki_temperature": helsinki_temperature,  # Chapter 3
          "arima_data": arima_data,                                          # Chapter 5
          "freshretailnet": freshretailnet,                                  # Chapter 5 and later
          "finland_temperature_hourly": finland_temperature_hourly,          # Chapter 7
          "cmapss": cmapss,                                                  # Chapter 11 and later
          "nab": nab, "skab": skab,                                          # Chapter 12
          "carparts": carparts,                                              # Chapter 13
          "finland_temperature_forecast": finland_temperature_forecast,      # Chapter 14
          "germany_power": germany_power, "germany_weather": germany_weather,
          "germany_published_forecast": germany_published_forecast}          # Chapter 15

if __name__ == "__main__":
    for name in sys.argv[1:] or GROUPS:
        print("downloading", name)
        GROUPS[name]()
