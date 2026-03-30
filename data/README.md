# Data Layout

This repository does not ship raw datasets. This folder only documents the recommended local directory layout.

## Recommended Structure

```text
data/
|- swat/
|  \- SWaT_dataset.xlsx
|- swat_a6/
|  \- Dec2019_processed.xlsx
|- smd/
|  |- train/
|  |  \- machine-1-1.txt
|  |- test/
|  |  \- machine-1-1.txt
|  \- test_label/
|     \- machine-1-1.txt
\- tx/
   \- TX_data.csv
```

## Dataset Notes

### SWaT

- Download from the official provider or an authorized release channel.
- Place the Excel file under `data/swat/`.
- Example filename used by the maintained scripts: `data/swat/SWaT_dataset.xlsx`

### SWaT A6

- If you use the A6-related scripts, place the processed file under `data/swat_a6/`.
- Example filename used by some scripts: `data/swat_a6/Dec2019_processed.xlsx`

### SMD

- Download the benchmark files from the original SMD release or official project page.
- Place training, testing, and test label files under:
  - `data/smd/train/`
  - `data/smd/test/`
  - `data/smd/test_label/`

### TX

- It is not included in this repository.
- The sharing permission is currently under application.
- The dataset will be opened later if authorization is granted.
- If local access is available in your environment, place the CSV under `data/tx/`.

## Important

- Do not commit raw datasets into the public repository unless you have explicit redistribution permission.
- If your local filenames differ from the examples above, pass the actual paths through the corresponding command-line arguments.
