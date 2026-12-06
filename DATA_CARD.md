# Data card

## Bundled prices

- Region: NSW1, Australian National Electricity Market.
- Source: AEMO public monthly PRICE_AND_DEMAND CSVs.
- Coverage: 2025-01-01 to 2026-11-30, 30-minute interval-start timestamps.
- Unit: nominal AUD/MWh; fixed AEST (UTC+10), no daylight saving.
- Transformation: five-minute interval ends shifted back five minutes; arithmetic
  mean of six RRP observations per half hour. Negative prices and spikes retained.
- Provenance: `data/provenance_2025.json`, `provenance_2026.json`,
  `provenance_2026_Q3.json`, and `provenance_2026_OctNov.json`.
- Integrity: processed data hashes in `models/n3/baseline_manifest.json`; raw
  download hashes in the provenance files.

## Original N3 time split

| Purpose | Inclusive calendar dates |
|---|---|
| Training | 2025-01-08 – 2025-08-31 |
| Checkpoint validation | 2025-09-01 – 2025-10-31 |
| Historical descriptive replay | 2025-11-01 – 2025-12-31 |
| Default post-training evaluation | 2026-01-01 – 2026-03-31 |
| Published pooled retrospective evaluation | 2026-01-01 – 2026-11-30 |

All 2026 evaluation periods have been examined during previous experiments.
Legacy filenames containing `SEALED` or `AUDIT` describe their historical roles,
not current independent-holdout status. The January 1–7 training-year buffer is
preserved to match the original protocol.

## Decision information

At interval t, the policy observes price[t−1], SOC and time-of-day information.
Settlement and reward use price[t]. This avoids feeding the current settlement
price into that interval's decision, but does not reproduce NEM bidding lead
times, publication vintages, dispatch instructions or settlement rules.

## User CSVs

The first complete day is warm-up. Training uses the remaining days in a
chronological 70/15/15 split. Standardization is fitted on training prices only;
checkpoint choice uses validation only. A user who tunes against the test output
must subsequently describe it as development data, not independent evidence.

Files must pass the same full-day and interval checks as the bundled data.
Missing prices are rejected rather than silently interpolated. The app does not
infer currency, automatically resample data, or convert daylight-saving time.
See [format details](docs/DATA_FORMAT.md) and [data terms](DATA_LICENSE.md).
