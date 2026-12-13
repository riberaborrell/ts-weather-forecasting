# DWD station 04104 (Regensburg): data source check

Result of M0-WP1. Checked on 2026-11-12 against the DWD Open Data server.

## Station

| | |
|---|---|
| Station ID | 04104 |
| Name | Regensburg (Bayern) |
| Position | 49.0425 N, 12.1019 E |
| Height | 365 m |
| Parameter | `TT_TU`, hourly air temperature at 2 m, °C |

## Files

Base URL: `https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/air_temperature/`

| File | Period | Update | Quality control |
|---|---|---|---|
| `historical/stundenwerte_TU_04104_19480101_20251231_hist.zip` (3.6 MB) | 1948-01-01 to 2025-12-31 | Once a year | Checked (`QN_9` mostly 3, some 10 before 2006) |
| `recent/stundenwerte_TU_04104_akt.zip` (82 KB) | 2025-05-11 to 2026-11-11 | Daily, rolling last ~500 days | Not finished, values may still change |

Other useful files in the same folders:

- `historical/TU_Stundenwerte_Beschreibung_Stationen.txt`: station list.
- `DESCRIPTION_obsgermany_climate_hourly_air_temperature_en.pdf`: product description (format, quality levels, license).

Each zip contains the data file `produkt_tu_stunde_<from>_<to>_04104.txt` plus metadata files
(`Metadaten_Parameter_tu_stunde_04104.txt`, `Metadaten_Fehlwerte_*.txt`, `Metadaten_Geraete_*.txt`, ...).

## Format

```
STATIONS_ID;MESS_DATUM;QN_9;TT_TU;RF_TU;eor
       4104;1948010101;    5;  -4.1;  90.0;eor
```

- Separator `;`, with padded whitespace around the values (`skipinitialspace=True` in pandas).
- `MESS_DATUM` is `YYYYMMDDHH`.
- Missing value marker: `-999`.
- `RF_TU` (relative humidity) is not used in M0.
- Metadata files are Latin-1 encoded.

## Coverage and overlap

| | Rows | First | Last | `TT_TU` missing |
|---|---|---|---|---|
| historical | 683,759 | 1948-01-01 01:00 | 2025-12-31 23:00 | 168 |
| recent | 13,200 | 2025-05-11 00:00 | 2026-11-11 23:00 | 3 |

- No duplicate timestamps inside either file.
- **Overlap:** 5,640 hours, 2025-05-11 to 2025-12-31. Values and `QN_9` flags are identical in the overlap.
- Merged, 2001-01-01 to 2026-11-11 gives 226,704 hourly slots, all present as rows (missing values are `-999` rows, not absent rows), so the index is already regular.
- The last observation, and so the latest possible `t0`, is **2026-11-11 23:00 UTC**.
- Value range since 2001: -18.8 °C to 39.4 °C, mean 9.9 °C.

## Gaps since 2001-01-01

168 missing hours in 10 gaps. Only the gaps of 3 hours or less are interpolated under the M0 gap policy.

| Start (UTC) | Hours | Within policy (≤ 3h) |
|---|---|---|
| 2013-06-30 00:00 | 4 | no |
| 2014-11-04 09:00 | 5 | no |
| 2015-08-14 10:00 | 10 | no |
| 2015-08-15 08:00 | 55 | no |
| 2015-08-29 10:00 | 49 | no |
| 2022-05-02 15:00 | 5 | no |
| 2022-05-04 02:00 | 32 | no |
| 2024-07-01 08:00 | 3 | yes |
| 2025-04-08 08:00 | 2 | yes |
| 2025-10-07 09:00 | 3 | yes |

The two gaps in May 2022 fall inside the planned validation year.

## Quality flag `QN_9`

Values present since 2001: 1, 3 and 10. From 2006 to 2025 the flag is 3 throughout.

| QN | Meaning |
|---|---|
| 1 | Only formal control |
| 2 | Controlled with individually defined criteria |
| 3 | Automatic control and correction |
| 5 | Historic, subjective procedures |
| 7 | Second control done, before correction |
| 8 | Quality control outside routine |
| 9 | Not all parameters corrected |
| 10 | Quality control finished, all corrections finished |

Source: the DWD product description. No rows are dropped by flag in M0; the flag is kept for reference.

## Time basis

The values are in **UTC**, except for some months stored in **MEZ (UTC+1)**, according to
`Metadaten_Parameter_tu_stunde_04104.txt`. Since 2001 these are:

| From | To | Basis |
|---|---|---|
| 2002-06-01 | 2002-06-30 | MEZ |
| 2002-10-01 | 2002-11-01 | MEZ |
| 2002-12-01 | 2003-01-01 | MEZ |
| 2003-12-01 | 2004-01-01 | MEZ |

Everything else from 2001-01-01 on is UTC. From 2004-01-01 to the end of the record the data is continuously UTC.

## License and attribution

[Creative Commons BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated in the DWD product description.

Suggested attribution: *Deutscher Wetterdienst (DWD), Climate Data Center (CDC), hourly station observations of air temperature, station Regensburg (04104).*

## Decisions for M0-WP2

1. **MEZ months:** the dataset starts at 2004-01-01, where everything is UTC.
2. **Overlap preference:** the historical file wins (it is quality-controlled). The values are identical today. The recent file only supplies dates after the historical file ends.
