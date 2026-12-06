# `bench/sdnist/`: SDNist outside the lock

SDNist 2.3.0 writes a deidentified data report for a CSV against one of its bundled ACS 2019
targets, `MA`, `TX` or `NATIONAL`. It is the version the NIST CRC archive's reports were made
with (ADR [`research/crc-acs-comparison`](../../docs/adr/research/crc-acs-comparison.md)). It
runs here, in its own hashed environment on Python 3.11, because its exact numpy and scipy
requirements need Python below 3.12 (ADR
[`tooling/benchmark-tools-outside-the-lock`](../../docs/adr/tooling/benchmark-tools-outside-the-lock.md)).

- `requirements.in` names SDNist; `requirements.txt` is compiled from it with hashes for Python
  3.11.
- `score.py` runs `python -m sdnist.report <csv> <target> --data-root <dir>` in a temporary
  working directory and writes every numeric leaf of the report's `report.json`, reached through
  objects only, as one JSON object keyed by its dotted path. `--data-root` names the extracted
  CRC bundle, so SDNist downloads nothing. It imports no `bko`; `python -m bko.evaluate sdnist`
  runs it as a subprocess.
- `tests/test_score.py` scores the bundle's own Massachusetts excerpt against target `MA` under
  the real SDNist, over the data root `bko.datasets.crc.data_root` extracts from the verified
  snapshot in `data/`.

`make sdnist-env` builds `.venv` here and `make sdnist-test` runs the test; neither is part of
the gate ([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
