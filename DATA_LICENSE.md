# Data attribution and terms

Code and bundled model weights are MIT licensed. AEMO prices are **not**
relicensed under MIT.

Author: Australian Energy Market Operator (AEMO). Source:
[aggregated NEM data](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data).
Use of the source material is subject to
[AEMO copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions).
Retain accurate attribution when reusing the price data.

Public NSW1 five-minute regional reference prices are converted to half-hour
constant-power blocks: subtract five minutes from interval-end timestamps, then
average six RRP observations. Times are fixed AEST (UTC+10), without daylight
saving. Source URLs, retrieval times and raw hashes are in `data/provenance*.json`.
The example CSV is a seven-day extract of the same transformed NSW1 data.

These files reflect data available when downloaded, including possible revisions.
They are not a reconstruction of the information available to market participants
at each historical publication time. Simulated dispatch is produced by this
project and is not an AEMO dispatch instruction. Neither AEMO nor UNSW endorses
this project. Users are responsible for having permission to upload their data.
