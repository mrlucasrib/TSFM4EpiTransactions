# LaTeX Tables with Pandas - Complete Guide

## Overview

This directory contains complete tools and generated LaTeX tables for scientific publication. All tables are generated using **pandas `.to_latex()` method** with custom formatting.

## Generated Tables

### 1. **table_dataset_styled.tex** (1.7 KB)
- **Purpose**: Overview of epidemiological dataset
- **Features**:
  - Alternating row colors (gray 0.95) for readability
  - 27 diseases with time point counts and prediction records
  - Bold headers and proper formatting
  - Labeled and captioned for cross-referencing
- **LaTeX Requirements**: `\usepackage{xcolor}`

### 2. **table_summary_statistics.tex** (660 B)
- **Purpose**: Dataset statistics summary
- **Content**:
  - Number of diseases (27)
  - Total prediction files (1,449)
  - Time point ranges (min: 22, max: 794)
  - Mean and median time points
- **Use Case**: Quick reference for dataset characteristics

### 3. **table_model_comparison.tex** (1.2 KB)
- **Purpose**: Model performance comparison
- **Features**:
  - Multicolumn headers grouping MASE and CRPS metrics
  - 6 models compared: auto_arima, auto_ets, auto_theta, chronos-t5-base, moirai-base, moirai-moe-base
  - Mean and standard deviation for each metric
  - Chronos-t5-base shows best overall performance
- **LaTeX Requirements**: `\usepackage{booktabs}`

### 4. **all_tables.tex** (13 KB)
- **Purpose**: Combined document with all tables
- **Structure**: Can be used as standalone or included in larger document

## Python Scripts

### `generate_latex_tables_styled.py`
Advanced table generation with multiple styles:
```bash
python3 reports/generate_latex_tables_styled.py
```

**Features**:
- Alternating row colors
- Multicolumn headers
- Decimal formatting
- Summary statistics calculation
- Model performance aggregation

### `latex_table_gallery.py`
Documentation and examples:
```bash
python3 reports/latex_table_gallery.py
```

Displays:
1. Four table style examples (Booktabs, Colors, Multicolumn, Landscape)
2. Integration examples (minimal, academic paper, with references)
3. pandas `.to_latex()` quick reference
4. Common formatting patterns
5. Special characters and escaping guide

### `generate_latex_tables.py`
Original comprehensive generation script:
```bash
python3 reports/generate_latex_tables.py
```

## Integration Examples

### Minimal LaTeX Document
```latex
\documentclass{article}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{pdflscape}

\begin{document}

\section{Results}

\input{latex_tables/table_dataset_styled.tex}
\input{latex_tables/table_summary_statistics.tex}
\input{latex_tables/table_model_comparison.tex}

\end{document}
```

### In Academic Manuscript
```latex
\documentclass[conference]{IEEEtran}
\usepackage{booktabs}
\usepackage{xcolor}

\section{Experimental Results}

Table~\ref{tab:dataset_colored} shows the dataset overview with 27 diseases.

\input{../latex_tables/table_dataset_styled.tex}

Model comparison is presented in Table~\ref{tab:model_summary}.

\input{../latex_tables/table_model_comparison.tex}
```

## Key Formatting Principles

### 1. **Booktabs Style** (Publication Quality)
- No vertical lines (cleaner appearance)
- Heavy horizontal rules: `\toprule`, `\midrule`, `\bottomrule`
- Professional appearance preferred in journals
- Requires: `\usepackage{booktabs}`

### 2. **Row Colors** (Readability)
- Alternating gray: `\rowcolor[gray]{0.95}`
- Improves readability in wide tables
- Subtle coloring preserves professional look
- Requires: `\usepackage{xcolor}`

### 3. **Multicolumn Headers** (Organization)
- Groups related metrics: `\multicolumn{2}{c|}{\textbf{MASE}}`
- Uses `\cline{2-5}` for partial horizontal lines
- Hierarchical column organization
- Improves table comprehension

### 4. **Landscape Tables** (Wide Content)
- Use for tables with many columns
- `\begin{landscape}...\end{landscape}`
- Reduces font: `\small`, `\footnotesize`
- Requires: `\usepackage{pdflscape}`

## pandas `.to_latex()` Quick Reference

### Basic Usage
```python
df.to_latex('output.tex', index=False)
```

### With Formatting
```python
# Format floats to 4 decimal places
df.to_latex(float_format='{:.4f}'.format)

# Custom lambda formatting
df.to_latex(float_format=lambda x: f'{x:>10.2f}')

# Percentage formatting
df.to_latex(float_format=lambda x: f'{x*100:.1f}%')
```

### With Wrapper (Table Environment)
```python
latex = "\\begin{table}[htbp]\n"
latex += "\\centering\n"
latex += df.to_latex(index=False, escape=False)
latex += "\\end{table}\n"

with open('table.tex', 'w') as f:
    f.write(latex)
```

### Key Parameters
| Parameter | Default | Purpose |
|-----------|---------|---------|
| `index` | True | Include row indices |
| `header` | True | Include column names |
| `escape` | True | Escape special LaTeX chars |
| `float_format` | None | Format numeric columns |
| `longtable` | False | Use longtable for long tables |
| `multirow` | False | Support merged rows |
| `multicolumn` | False | Support merged columns |

## LaTeX Preamble Requirements

Include this in your document's preamble:

```latex
% Professional table formatting
\usepackage{booktabs}          % For \toprule, \midrule, \bottomrule
\usepackage{xcolor}            % For \rowcolor and color support
\usepackage{pdflscape}         % For landscape tables
\usepackage{multirow}          % For merged cells
\usepackage{makecell}          % For cell customization

% Optional: for better table control
\usepackage{tabularx}          % For flexible column widths
\usepackage{tabulary}          % For automatic column sizing
```

## Special Characters in LaTeX Tables

When escaping is OFF (`escape=False`), use these codes:

| Character | Code | Example |
|-----------|------|---------|
| Underscore | `\_` | `my\_var` |
| Percent | `\%` | `50\%` |
| Ampersand | `\&` | `A \& B` |
| Hash | `\#` | `\#tag` |
| Braces | `\{`, `\}` | `\{x\}` |
| Tilde | `\textasciitilde` | `~temp~` |

## Common Issues & Solutions

### Issue: Table too wide
**Solution**: Use landscape mode or reduce font size
```latex
\scriptsize
\begin{tabular}{...}
...
\end{tabular}
```

### Issue: Column text truncated
**Solution**: Use `tabularx` or `tabulary` environments
```python
# In pandas:
df['Long_Name'] = df['Long_Name'].str.slice(0, 20) + '...'
```

### Issue: Numbers formatting inconsistent
**Solution**: Use float_format parameter
```python
df.to_latex(float_format='{:.4f}'.format)
```

### Issue: Special characters showing as garbage
**Solution**: Ensure UTF-8 encoding and use escape=True
```python
df.to_latex(encoding='utf-8', escape=True)
```

## File Locations

```
/workspaces/TSACP/reports/
├── latex_tables/
│   ├── table_dataset_styled.tex          # Disease overview with colors
│   ├── table_summary_statistics.tex      # Dataset summary stats
│   ├── table_model_comparison.tex        # Model performance metrics
│   └── all_tables.tex                    # Combined document
├── generate_latex_tables_styled.py       # Advanced table generator
├── generate_latex_tables.py              # Original comprehensive generator
├── latex_table_gallery.py                # Gallery & reference
├── dataset_overview_simple.py            # Simple CSV export
├── dataset_metrics_overview.py           # Detailed metrics analysis
└── LATEX_TABLES_GUIDE.md                 # This file
```

## Usage Workflow

### 1. Generate Tables
```bash
cd /workspaces/TSACP
python3 reports/generate_latex_tables_styled.py
```

### 2. View Generated Files
```bash
ls -lh reports/latex_tables/
```

### 3. Include in LaTeX
Copy the `.tex` files to your project and use:
```latex
\input{relative/path/to/latex_tables/table_dataset_styled.tex}
```

### 4. Compile
```bash
pdflatex document.tex
```

## Example Complete LaTeX Document

Save as `document.tex`:

```latex
\documentclass{article}
\usepackage[utf-8]{inputenc}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{hyperref}

\title{Epidemiological Time Series Forecasting}
\author{Your Name}
\date{\today}

\begin{document}

\maketitle

\section{Dataset}

The epidemiological dataset contains surveillance data from the Brazilian 
health system (SINAN). Table~\ref{tab:dataset_colored} provides an overview 
of the dataset composition.

\input{latex_tables/table_dataset_styled.tex}

\section{Summary Statistics}

Key statistics are presented in Table~\ref{tab:summary_stats}.

\input{latex_tables/table_summary_statistics.tex}

\section{Model Performance}

Table~\ref{tab:model_summary} shows the performance comparison across six 
different forecasting models.

\input{latex_tables/table_model_comparison.tex}

\end{document}
```

## Tips for Publication

1. **Use booktabs style** for journals (they often require it)
2. **Keep colors subtle** (gray 0.95 is professional)
3. **Match table captions** to your paper's style
4. **Use `\label{}` for cross-references** (e.g., "Table~\ref{tab:...}")
5. **Test compilation** with your specific document class
6. **Check journal requirements** before formatting

## Data Statistics Summary

- **Diseases**: 27 epidemiological diseases
- **Total Records**: 9,337,203 prediction records
- **Time Points**: Range from 22 to 794 months
- **Mean**: 508.9 time points per disease
- **Prediction Files**: 1,449 total
- **Models**: 6 baseline + foundation models

## Contact & Support

For table customization or format changes, modify the generator scripts:
- Edit `generate_latex_tables_styled.py` for styling
- Edit `generate_latex_tables.py` for comprehensive metrics
- Run `python3 latex_table_gallery.py` to see all available styles

---
**Generated**: 2024
**Format**: LaTeX tables with pandas
**Compatibility**: pdfLaTeX, XeLaTeX, LuaLaTeX
