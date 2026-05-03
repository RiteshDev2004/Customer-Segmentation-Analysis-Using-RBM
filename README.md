# Boltzmann Machine Customer Segmentation - CIA Assignment

## Files
- `boltzmann_customer_segmentation.py` — Complete Python script with all 4 tasks.
- `requirements.txt` — Python dependencies.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python boltzmann_customer_segmentation.py
```

The script automatically downloads the **UCI Online Retail II** dataset via `ucimlrepo`, cleans it, preprocesses it, binarizes purchase patterns, trains a `BernoulliRBM` (Restricted Boltzmann Machine), clusters customers into segments, and generates three visualization PNGs.

## Convert to Jupyter Notebook (for PDF export)
```bash
pip install jupytext
jupytext --to notebook boltzmann_customer_segmentation.py
```
Then open the generated `.ipynb` in Jupyter Lab / VS Code, run all cells, and export to PDF via **File → Export Notebook As → PDF**.

## Assignment Tasks Covered
1. **Task 1** — Load Online Retail II and clean data (remove missing Customer ID, missing Description, cancelled invoices, negative quantities/prices).
2. **Task 2** — Preprocess: select top 200 items, encode `Country`, scale numerical features (`Quantity`, `Price`, `Invoices`).
3. **Task 3** — Transform into binary customer-item matrix (purchased = 1, not purchased = 0).
4. **Task 4** — Train a `BernoulliRBM` (Boltzmann Machine variant) to learn the probability distribution, then segment customers with K-Means on the hidden representations.
