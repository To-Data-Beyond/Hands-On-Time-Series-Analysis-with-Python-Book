# Datasets

Every dataset in the book is open and can be downloaded without an account. The files in this folder are the
versions the book was run with (downloaded between 15 November and 3 December 2026, data up to 31 December 2025; the CO2 series runs to November 2026). `get_data.py` downloads
fresh copies; agencies revise their numbers, so a fresh download can differ a little from the book.

| File | What it is | Source | License | Chapters |
|---|---|---|---|---|
| `energy_prices_daily.csv` | Daily spot prices: Brent and WTI crude oil (USD/barrel), Henry Hub natural gas (USD/MMBtu), New York Harbor heating oil (USD/gallon), 2010-2025 | U.S. Energy Information Administration, via FRED (series DCOILBRENTEU, DCOILWTICO, DHHNGSP, DHOILNYH) | Public domain (US government data) | 1, 3, 5 |
| `fi_electricity_load.csv` | Electricity load of Finland in MW, UTC timestamps, hourly 2019-2023 and every 15 minutes 2024-2025 | [Energy-Charts.info](https://www.energy-charts.info), Fraunhofer ISE (`public_power` API, production type "Load") | CC BY 4.0, attribution: energy-charts.info | 1 to 5, 7 to 11, 14 |
| `industrial_production_monthly.csv` | US industrial production index (2017 = 100), monthly, 2000-2025 | Board of Governors of the Federal Reserve System, via FRED (INDPRO) | Public domain | 1 |
| `gdp_growth_quarterly.csv` | US real GDP growth, percent change at an annual rate, quarterly, 2000-2025 | U.S. Bureau of Economic Analysis, via FRED (A191RL1Q225SBEA) | Public domain | 1 |
| `retail_sales_monthly.csv` | US retail sales in million USD, not seasonally adjusted: retail trade total (NAICS 44-45) and eight categories, monthly, 1992-2025 | U.S. Census Bureau, Monthly Retail Trade Survey, via FRED (MRTSSM44000USN, MRTSSM441USN, MRTSSM445USN, MRTSSM452USN, MRTSSM4541USN, MRTSSM447USN, MRTSSM448USN, MRTSSM444USN, MRTSSM446USN) | Public domain | 1, 3, 5, 7 |
| `AirQualityUCI.csv` | Hourly readings of gas sensors in an Italian city, March 2004 - April 2005 (as published: `;` separator, `,` decimals, -200 = missing) | S. De Vito, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality), doi:10.24432/C59K5F | CC BY 4.0 | 1 |
| `co2_weekly_mlo.csv` | Weekly mean CO2 at Mauna Loa (ppm), 1974-2026, as published (`#` comment lines, -999.99 = missing week) | NOAA Global Monitoring Laboratory | Public domain (US government data) | 2, 3 |
| `bike_sharing_daily.csv`, `bike_sharing_hourly.csv` | Daily and hourly rentals of Capital Bikeshare, Washington D.C., with the weather, 2011-2012 | H. Fanaee-T, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | CC BY 4.0 | 2, 4, 6, 7 |
| `air_passenger_miles_monthly.csv` | US air revenue passenger-miles (thousands), not seasonally adjusted, monthly, 2000-2025 | U.S. Bureau of Transportation Statistics, via FRED (AIRRPMTSI) | Public domain | 2 |
| `fi_generation_monthly.csv` | Finland's public net electricity generation by source, monthly mean in MW, 2019-2025 | Energy-Charts.info, Fraunhofer ISE (`public_power` API) | CC BY 4.0, attribution: energy-charts.info | 2 |
| `europe_load_daily.csv` | Daily mean electricity load (MW) of nine European countries, 2019-2025 | Energy-Charts.info, Fraunhofer ISE (`public_power` API) | CC BY 4.0, attribution: energy-charts.info | 2 |
| `natural_gas_consumption_monthly.csv` | US natural gas consumption (billion cubic feet), not seasonally adjusted, monthly, 2000-2025 | U.S. Energy Information Administration, via FRED (NATURALGAS) | Public domain | 3 to 5 |
| `ecommerce_sales_quarterly.csv` | US e-commerce retail sales (million USD), not seasonally adjusted, quarterly, 1999-2025 | U.S. Census Bureau, via FRED (ECOMNSA) | Public domain | 3 |
| `helsinki_temperature_daily.csv` | Daily mean air temperature in Helsinki (°C), 1940-2025 | Open-Meteo historical weather API (ERA5 reanalysis) | CC BY 4.0, "Weather data by Open-Meteo.com" | 3 to 5 |
| `utilities_production_monthly.csv` | US industrial production of electric and gas utilities (2017 = 100), not seasonally adjusted, monthly, 1972-2025 | Board of Governors of the Federal Reserve System, via FRED (IPG2211A2N) | Public domain | 5 |
| `world_co2_emissions.csv` | World CO2 emissions from fossil fuels and industry (million tonnes per year), 1950-2023 | Our World in Data (Global Carbon Budget) | CC BY 4.0 | 5 |
| `freshretailnet/` (download only, ~115 MB) | FreshRetailNet-50K: 50,000 store-product series of fresh-food sales, 90 + 7 days, with stock-out hours, discounts, holidays and weather | Dingdong-Inc, [Hugging Face](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | CC BY 4.0 | 5, 7, 9, 10, 13, 15 |
| `finland_temperature_hourly.csv` | Hourly air temperature in Helsinki, Tampere and Oulu (°C), UTC, 2019-2025 | Open-Meteo historical weather API (ERA5 reanalysis) | CC BY 4.0, "Weather data by Open-Meteo.com" | 7 to 11, 14 |
| `cmapss/` (download only, ~12 MB) | NASA C-MAPSS: simulated run-to-failure sensor data of turbofan engines (Saxena et al., PHM08) | [NASA Open Data Portal](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) | Public access; the portal lists no license, so the data is not stored here | 11, 12 |
| `nab_machine_temperature.csv`, `nab_nyc_taxi.csv`, `nab_labels.json` | Temperature of an industrial machine (every 5 minutes, Dec 2013 - Feb 2014) and NYC taxi passengers (every 30 minutes, Jul 2014 - Jan 2015), with the labeled anomaly windows | [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) | MIT | 12 |
| `skab/` (download only) | SKAB: a water pump test bench, 8 sensors every second, 34 experiments with labeled faults | [Skoltech Anomaly Benchmark](https://github.com/waico/SKAB) | GPL-3.0, so the data is not stored here | 12 |
| `carparts/` (download only) | Monthly sales of 2,674 car parts, January 1998 - March 2002 (Hyndman et al., 2008) | Monash Time Series Forecasting Repository, [Zenodo record 4656022](https://zenodo.org/records/4656022) | CC BY 4.0 | 13 |
| `finland_temperature_forecast.csv` | Temperature forecast made 24 hours before each hour for Helsinki, Tampere and Oulu (°C), UTC, from 19 January 2024 | Open-Meteo Previous Runs API | CC BY 4.0, "Weather data by Open-Meteo.com" | 14 |
| `germany_power.csv`, `germany_solar_capacity.csv` | Germany's hourly electricity load and solar generation (MW, UTC), 2019-2025, and installed solar capacity at the end of each month (GW) | Energy-Charts.info, Fraunhofer ISE (`public_power` and `installed_power` APIs) | CC BY 4.0, attribution: energy-charts.info | 15 |
| `germany_weather.csv`, `germany_weather_forecast.csv` | Hourly temperature and solar radiation in eight German cities (UTC): measured 2019-2025, and forecast 24 and 48 hours ahead, 2024-2025 | Open-Meteo historical weather API (ERA5) and Previous Runs API | CC BY 4.0, "Weather data by Open-Meteo.com" | 15 |
| `germany_published_forecast.csv` | The published day-ahead forecasts of Germany's load and solar generation (MW, UTC), 2024-2025 | Energy-Charts.info, Fraunhofer ISE (`public_power_forecast` API) | CC BY 4.0, attribution: energy-charts.info | 15 |

FRED is the Federal Reserve Bank of St. Louis's economic data service (https://fred.stlouisfed.org). Open-Meteo's free
API is for non-commercial use (education included); a commercial project needs one of its paid plans. The folders marked
"download only" are created by `get_data.py` (for example `python get_data.py freshretailnet`) and are not stored in git.
