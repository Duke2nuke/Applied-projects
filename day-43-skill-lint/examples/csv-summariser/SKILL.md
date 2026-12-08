---
name: csv-summariser
description: Summarise a CSV file into row counts and column stats. Use when you need a quick overview of a CSV before analysing it.
license: MIT
metadata:
  author: example
  version: '1.0'
---

# CSV Summariser

Count rows and describe each column of a CSV file.

## When to use

Use when someone hands you a CSV and asks "what is in this?" before any
real analysis starts.

## How

Run the helper script:

```bash
python scripts/summarise.py data/sample.csv
```

See the [format reference](references/format.md) for the output columns.
