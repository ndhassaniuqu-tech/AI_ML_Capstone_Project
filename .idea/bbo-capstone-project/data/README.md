# Data

| File | What it is |
|---|---|
| `observations.csv` | Every query I submitted (Rounds 1–10 so far) and the output the portal returned. Columns: `week, function, query, output`. |
| `function_1/` … `function_8/` | *(Optional, not included)* The course's 10 initial points per function: `initial_inputs.npy` and `initial_outputs.npy`. |

## Updating after each round

1. Find the outputs for your latest queries in the capstone portal.
2. Paste each one into the `output` column of the matching row (`week` = round number).
3. Add the new round's queries as new rows with an empty `output`.

## Notes

- The Stage 2 scripts skip rows with an empty `output`, so the file can hold queries that have not been answered yet.
- Every load checks that each function has the expected number of inputs (2, 2, 3, 4, 4, 5, 6, 8) and stops if not.
- If the course's initial files are missing, the scripts work from `observations.csv` alone (a GP needs at least 5 points with outputs per function).
- Full documentation of this dataset: [`docs/data_sheet.md`](../docs/data_sheet.md).
