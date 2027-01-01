# Carbon Sequestration Estimator

Finds vegetation in aerial photos and shows an illustrative carbon uptake pattern. A modelling prototype, not verified carbon accounting.

## Run and check

- Run: `streamlit run app.py` for the full app, `python carbon-demo/server.py` for the offline demo, or open `portfolio/index.html`.
- Check: `python scripts/check.py`. It runs the synthetic tests and opens both static pages. Work joins only if nothing here that passes today stops passing.

## Where things live

- Current version: this public repo. Every task starts from it, and finished work goes straight into it.
- Old unsorted changes: kept privately by the owner, not in this repo.
- Data: Sample aerial images are in `geonrw_samples/`.

## Decisions

- 2026-12-31: The app never reports carbon totals: species and growth numbers are assumptions, and nothing was measured in the field.
- 2026-12-31: The other files in `tests/` are manual scripts that need heavy map packages, so the check leaves them out.

## Tried, not kept

