# Portfolio static root manifest

Static root: `portfolio/`. Open `index.html` locally. These four files are the complete browser-only root; there are no external assets or services.

| File | SHA-256 |
| --- | --- |
| `exhibit.html` | `406aa86fb854fb63a5a7d67d9ec2fd678856bc02af84db622443bfa8af33809a` |
| `index.html` | `84750aeba9491480a9f9725190ca8e5c48cf3c67985225fc07125f3ba00bf600` |
| `model.js` | `aa0cf5007781d30d0c57fd2c4ef6965468bcc9a340504840064a7909b705b2eb` |
| `synthetic-demo-capture.png` | `5998095cd3c05e83e94cd62b3f59df5ba1eceb45fd8cf1774a3686931ac96b9d` |

The capture is the prior Python-backed synthetic demo, not a screenshot of the static port. `exhibit.html` is derived from `carbon-static/index.html` at `35f10cd` with responsive CSS adjustments; `model.js` remains identical to `carbon-static/model.js`.

Verification: `python -m pytest tests/test_numerics.py tests/test_demo.py tests/test_static_parity.py -q` (23 passed); `node --check portfolio/model.js`; candidate model compared byte-for-byte with `carbon-static/model.js`; responsive layout assessed by static CSS reasoning. An actual visual check and browser interaction were not run.

No deployment.
