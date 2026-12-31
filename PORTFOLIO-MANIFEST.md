# Portfolio static root manifest

Static root: `portfolio/`. Open `index.html` locally. These four files are the complete browser-only root; there are no external assets or services.

| File | SHA-256 |
| --- | --- |
| `exhibit.html` | `69378a64de05057217d6c7aabe186e1b2bff5b2b124f5eca22a31e70e5441b1e` |
| `index.html` | `d320ccf7093560b01784d97d6cc64af79431d08a66e37e4e4aede6968d07da9b` |
| `model.js` | `aa0cf5007781d30d0c57fd2c4ef6965468bcc9a340504840064a7909b705b2eb` |
| `synthetic-demo-capture.png` | `5998095cd3c05e83e94cd62b3f59df5ba1eceb45fd8cf1774a3686931ac96b9d` |

The capture is the prior Python-backed synthetic demo, not a screenshot of the static port. `exhibit.html` and `model.js` are copies of `carbon-static/` from `35f10cd`.

Verification: `python -m pytest tests/test_numerics.py tests/test_demo.py tests/test_static_parity.py -q` (23 passed); `node --check portfolio/model.js`; copied exhibit and model compared byte-for-byte with `carbon-static/`. Browser rendering and interaction, including mobile layout, were not checked in this turn. The inherited exhibit may overflow on narrow screens.

No deployment.
