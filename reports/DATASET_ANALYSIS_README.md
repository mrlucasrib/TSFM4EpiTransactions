# Dataset and Metrics Overview Scripts

## Overview
These scripts analyze the epidemiological time series forecasting dataset and generated prediction metrics. They extract disease names (in Portuguese) and count the number of time points per disease.

## Files Created

### 1. `dataset_overview_simple.py` (Recommended)
**Simple, clean script for quick analysis**

**Usage:**
```bash
python3 /workspaces/TSACP/reports/dataset_overview_simple.py
```

**Output:**
- Prints a formatted table of all diseases with their time point counts
- Generates `disease_dataset_overview.csv` with complete statistics
- Shows summary statistics (total records, min/max time points, etc.)

**Features:**
- Minimal dependencies
- Fast execution
- CSV export for further analysis

---

### 2. `dataset_metrics_overview.py`
**Comprehensive script with metrics analysis**

**Usage:**
```bash
python3 /workspaces/TSACP/reports/dataset_metrics_overview.py
```

**Output:**
- Detailed disease information table
- Metrics file statistics (CRPS, MASE, Coverage)
- Preview of metric values
- Lists all available metric files

---

## Generated Outputs

### `disease_dataset_overview.csv`
CSV file containing:
- **Disease Code**: 4-letter code (e.g., CHAG, CHIK)
- **Disease Name (Portuguese)**: Full disease name
- **Time Points**: Number of temporal observations (varies by disease)
- **Total Records**: Total prediction records for that disease
- **Prediction Files**: Number of parquet files processed

**Sample rows:**
```
CHAG,Doença de Chagas Aguda,626,145224,54
CHIK,Febre de Chikungunya,421,416403,54
LTAN,Leishmaniose Tegumentar Americana,794,803115,54
```

---

## Dataset Summary

### Size & Coverage
- **Total Diseases:** 27
- **Total Prediction Records:** 9,337,203
- **Total Files Processed:** 1,449

### Time Points Range
- **Minimum:** 22 (Pneumoconioses)
- **Maximum:** 794 (Leishmaniose Tegumentar Americana)
- **Average:** ~509 time points per disease

### Disease List with Time Points
1. CHAG - Doença de Chagas Aguda (626 points)
2. CHIK - Febre de Chikungunya (421 points)
3. COQU - Coqueluche (641 points)
4. DERM - Dermatoses ocupacionais (605 points)
5. ESQU - Esquistossomose (634 points)
6. EXAN - Doença exantemáticas (732 points)
7. FMAC - Febre Maculosa (613 points)
8. FTIF - Febre Tifóide (548 points)
9. HANS - Hanseníase (706 points)
10. HEPA - Hepatites Virais (500 points)
11. LEIV - Leishmaniose Visceral (777 points)
12. LERD - LER/Dort (569 points)
13. LTAN - Leishmaniose Tegumentar Americana (794 points)
14. MALA - Malária (604 points)
15. MENI - Meningite (535 points)
16. NTRA - Notificação de Tracoma (357 points)
17. PFAN - Paralisia Flácida Aguda (526 points)
18. PNEU - Pneumoconioses realizadas ao trabalho (22 points)
19. SDTA - Surto Doenças Transmitidas por Alimentos (420 points)
20. SIFA - Sífilis Adquirida (404 points)
21. SIFC - Sífilis Congênita (527 points)
22. SIFG - Sífilis em Gestante (505 points)
23. TOXC - Toxoplasmose Congênita (179 points)
24. TOXG - Toxoplasmose Gestacional (143 points)
25. TRAC - Inquérito de Tracoma (322 points)
26. VARC - Varicela (634 points)
27. ZIKA - Zika Vírus (396 points)

---

## Data Source

**Prediction Data:**
- Location: `/workspaces/TSACP/artifacts_conformal/predictions/conformal/`
- Format: Parquet files
- Structure: Disease code + model + context/prediction parameters

**Metrics Data:**
- Location: `/workspaces/TSACP/reports/probabilistic/`
- Formats: CSV, LaTeX tables
- Includes: CRPS, MASE, Coverage metrics for probabilistic predictions

---

## Notes

- Time points are extracted from the first prediction file for each disease (typically consistent across models)
- Each disease has predictions from 54 different model-parameter combinations
- Portuguese disease names are automatically mapped from disease codes
- All scripts use the disease mapping provided by the user at the beginning of this project

---

## Quick Reference Commands

```bash
# Run simple overview (recommended)
python3 /workspaces/TSACP/reports/dataset_overview_simple.py

# View the CSV output
cat /workspaces/TSACP/reports/disease_dataset_overview.csv | column -t -s,

# View specific disease info
grep "CHAG\|ZIKA" /workspaces/TSACP/reports/disease_dataset_overview.csv

# Run comprehensive analysis
python3 /workspaces/TSACP/reports/dataset_metrics_overview.py > /tmp/full_report.txt
```

