# Carbon Static Exhibit

Standalone, zero-dependency static HTML/CSS/JS port of the offline synthetic demo from local commit `e9e79a7` (`carbon-demo/`). No Python server, no network requests, no external assets, and no satellite/real imagery are required.

## Open locally

Open `carbon-static/index.html` directly in a browser, or serve this folder with any static file server:

```bash
python -m http.server 8080 --directory carbon-static
```

Then visit `http://127.0.0.1:8080/`.

## Files

- `index.html` — self-contained exhibit UI covering *what*, *how*, *how well*, interactive species and pixel-size controls, raw vs display-normalized proxy comparison, live checks, recorded JS/Python parity table, and branch lineage.
- `model.js` — deterministic JS implementation of the authored 48×32 synthetic tile, raw `(G−R)/(R+G+B+ε)` proxy, mask-only display stretch, Gaussian species assignment, per-pixel uptake calculation, and recorded Python reference cases from commit `e9e79a7`.

## Scope & caveats

- Derived from local individual branch `individual/pseudo-ndvi-numerics` at commit `e9e79a7`. Team baseline `main` (`b4ef138`) and `carbon-demo/` are unchanged.
- Synthetic demonstration only: hand-made RGB colour patches, mask set by construction, and assumed species parameters.
- The proxy is **not measured NDVI** (no NIR band). No species identification, tree detection, ML, or field validation is claimed.
- Default rate: **0.170** kgCO₂/m²/yr; grass-heavy preset: **0.097** kgCO₂/m²/yr over **768** synthetic m² (at 1 m pixel size).
- Not exercised here: Streamlit `app.py`, JP2 loading, or `detectree`.
