# Tokyo Model Lab
A complete browser dashboard for the Home Credit competition research. The dashboard uses verified aggregate OOF results for 171,202 training rows and the 36 historical paired comparisons, with three split seeds, ROC curves, cumulative gains, feature missingness, ensemble composition, fold results and filtered CSV export.

Run locally with `python3 run.py`, then open http://127.0.0.1:9320/. On Vercel select Other, root ., output public, no build or install commands, and no environment variables.

All metrics are derived from the original saved evaluation. The public score is user-reported. The historical submission remains unchanged. No individual applicant data or predictions are exposed; this is a research showcase.
