# Security and sensitive data

This research app accepts CSV prices and has no connection to live equipment.
Do not upload confidential data to a public demo. Run locally when data are private.

Report ordinary bugs through repository issues. For a security issue, use GitHub's
private vulnerability reporting if it is available for this repository; otherwise
open an issue requesting a private contact without including exploit details,
credentials or private files. No response-time commitment is offered.

Uploaded values are parsed as data; the app does not execute CSV contents or load
user-supplied pickle models. Keep dependencies current and rerun baseline checks
before accepting upgrades. Do not commit `.streamlit/secrets.toml` or user data.
