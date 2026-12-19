# telltale-edge (Rust)

The latency-critical parts of TELLTALE for phones and edge boxes, with no Python runtime.

| Module | What it does |
|---|---|
| `clock` | NTP-style offset and drift estimate between glasses, phone and host (lowest-RTT quartile) |
| `window` | Jitter buffer that releases aligned 4 s audio/video windows; late streams are marked incomplete |
| `baseline` | Per-person robust baseline (median / MAD z-score) |
| `prosody` | Energy, pause structure and autocorrelation pitch, well under 1 ms per window |

The algorithms match `src/telltale/capture/sync.py` and `src/telltale/perception/` so results are comparable.

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```
