# Portfolio static root manifest

Static root: `portfolio/`. Open `index.html` locally. These four files are the complete browser-only root; there are no external assets or services.

| File | SHA-256 |
| --- | --- |
| `exhibit.html` | `817fee183ad09d1d64cca4668a1caeb40cfe1d35dd104ef9748a66e137bedf53` |
| `index.html` | `272067d18d4075756e39289a83d039f81e5a554139ba86db13fbe630afba5570` |
| `model.js` | `aa0cf5007781d30d0c57fd2c4ef6965468bcc9a340504840064a7909b705b2eb` |
| `synthetic-demo-capture.png` | `5998095cd3c05e83e94cd62b3f59df5ba1eceb45fd8cf1774a3686931ac96b9d` |

The capture is the prior Python-backed synthetic demo, not a screenshot of the static port. `exhibit.html` is derived from `carbon-static/index.html` at `35f10cd` with responsive CSS adjustments and a separate engineering follow-up section (`#engineering`) displaying the canonical `#1165` (`06013cdd`) benchmark record from `scripts/benchmark_results.json`. `model.js` remains content-identical to `carbon-static/model.js` (LF in `portfolio/model.js`, CRLF in the Windows checkout of `carbon-static/model.js`).

Verification: `python -m pytest -q tests/test_demo.py tests/test_numerics.py tests/test_static_parity.py` (127 passed); `node --check portfolio/model.js`; candidate `model.js` verified identical to `carbon-static/model.js` after CRLF/LF normalization; deterministic validation of `scripts/benchmark_results.json` derived medians/min/max/ratios, embedded exhibit numbers, offline self-containment (no external URLs or `fetch(`), and manifest SHA-256 hashes. No browser check, deploy, or license edit was run.

No deployment.
