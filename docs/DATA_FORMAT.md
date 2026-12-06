# CSV format / 数据格式

Required columns:

| Column | Meaning |
|---|---|
| `timestamp` | Start of a 30-minute interval, fixed AEST (UTC+10), no offset suffix |
| `price_aud_mwh` | Finite numerical settlement price, AUD/MWh; negatives allowed |

Other columns are ignored. Save UTF-8 CSV (a UTF-8 BOM is accepted). Use ascending
timestamps with no duplicates. Each day must have 48 rows from 00:00 to 23:30.
Every adjacent timestamp must be exactly 30 minutes apart, including day edges.
Do not use local daylight-saving clocks or include a timezone suffix.

```csv
timestamp,price_aud_mwh
2026-01-01 00:00:00,85.20
2026-01-01 00:30:00,-12.50
```

This two-line illustration is not a valid complete-day file. Use
[`nsw1_week.csv`](../data/examples/nsw1_week.csv) for a runnable example.

## Limits and time splits

- Maximum file size: 5 MiB; maximum duration: 1,826 complete days.
- Analysis: at least two complete days. Reserve the first day for price history.
- Training: at least 90 complete days. More data, including different market
  regimes, are preferable; 90 days is only a functional minimum.
- After warm-up, custom training uses whole-day boundaries at floor(70%×days)
  and floor(85%×days). The last segment is evaluated only after model selection.
- Original data use their original fixed calendar split instead of these ratios.

Missing rows, NaN/Inf, partial days and duplicate timestamps are errors. Negative
prices and extreme finite prices remain unchanged. The app neither resamples nor
clips uploads. Raw AEMO five-minute data therefore need preprocessing first.

价格单位和时区需要由上传者确认。程序无法判断一个数字实际代表澳元还是美元，
也不能凭无时区时间戳判断是否使用夏令时。其他地区数据可作为探索性迁移分析，
不能默认视为已验证适用。

## Privacy and downloads

The GitHub Pages demo runs analysis inside the visitor's browser; price CSVs are
not posted to a server. It loads public runtime/chart assets from CDNs. In the
full Streamlit application, uploads are processed on the machine hosting Python.
The app does not write uploads to its source tree or to a global data cache.
Analysis stays in the user's Streamlit session. Training writes into a unique
temporary directory and removes it on success or error. Process termination or
host failures can interrupt cleanup; avoid uploading sensitive data to a public
host. Results are not a durable storage service. Run locally for private data.
