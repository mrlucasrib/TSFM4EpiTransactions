# Complete LaTeX Tables with Pandas - Project Summary

## 🎯 Deliverables

### Generated LaTeX Table Files (4 .tex files)
Located in: `/workspaces/TSACP/reports/latex_tables/`

| File | Size | Purpose |
|------|------|---------|
| `table_dataset_styled.tex` | 2.1 KB | Disease overview with alternating row colors and 27 diseases |
| `table_summary_statistics.tex` | 399 B | Dataset summary (27 diseases, 1,449 files, time point stats) |
| `table_model_comparison.tex` | 704 B | Model performance with multicolumn headers (MASE & CRPS) |
| `all_tables.tex` | 13 KB | Combined document with all tables |

### Python Generator Scripts (3 main scripts)
Located in: `/workspaces/TSACP/reports/`

| Script | Size | Features |
|--------|------|----------|
| `generate_latex_tables_styled.py` | 8.6 KB | Color highlighting, multicolumn headers, statistics |
| `generate_latex_tables.py` | 9.1 KB | Comprehensive metrics, database aggregation |
| `latex_table_gallery.py` | 12 KB | Style gallery + integration examples |

### Utility Scripts
| Script | Purpose |
|--------|---------|
| `QUICK_REFERENCE_CARD.py` | 5-minute reference with examples |
| `dataset_overview_simple.py` | Quick CSV export |
| `dataset_metrics_overview.py` | Detailed metrics analysis |

### Documentation Files (2 markdown guides)
| File | Purpose |
|------|---------|
| `LATEX_TABLES_GUIDE.md` | Complete integration guide (9.6 KB) |
| `DATASET_ANALYSIS_README.md` | Dataset analysis documentation (4.3 KB) |

---

## 📊 Data Summary

- **Epidemiological Diseases**: 27 (dengue, zika, chikungunya, malaria, etc.)
- **Total Prediction Records**: 9,337,203
- **Time Point Range**: 22-794 months (avg: 508.9)
- **Prediction Files**: 1,449 parquet files
- **Models Analyzed**: 6 baseline + foundation models

---

## 🚀 Quick Start

### Step 1: Already Done! Tables Generated ✓
```bash
python3 /workspaces/TSACP/reports/generate_latex_tables_styled.py
```

### Step 2: Include in Your LaTeX Document
Create `document.tex`:
```latex
\documentclass{article}
\usepackage{booktabs}
\usepackage{xcolor}

\begin{document}

\section{Results}

\input{latex_tables/table_dataset_styled.tex}

\input{latex_tables/table_summary_statistics.tex}

\input{latex_tables/table_model_comparison.tex}

\end{document}
```

### Step 3: Compile
```bash
pdflatex document.tex
```

---

## 📋 Table Styles Included

### 1. Colored Dataset Table (professional with gray rows)
```latex
\rowcolor[gray]{0.95}  % Alternating row colors
\textbf{Code}          % Bold headers
\footnotesize          % Smaller font
\begin{tabular}{|l|l|r|r|r|}  % Boxed columns
```

### 2. Summary Statistics Table
- Clean tabular design
- Key metrics at a glance
- Variables: count, files, time points (min/max/mean)

### 3. Model Comparison Table
- Multicolumn headers grouping metrics
- MASE and CRPS for 6 models
- Mean and standard deviation columns

---

## 🎨 LaTeX Features Used

| Feature | Package | Example |
|---------|---------|---------|
| Professional rules | `booktabs` | `\toprule`, `\midrule`, `\bottomrule` |
| Row colors | `xcolor` | `\rowcolor[gray]{0.95}` |
| Multicolumn headers | standard | `\multicolumn{2}{c|}{\textbf{MASE}}` |
| Partial lines | standard | `\cline{2-5}` |
| Bold text | standard | `\textbf{...}` |
| Landscape tables | `pdflscape` | `\begin{landscape}...\end{landscape}` |

---

## 📝 Pandas Integration

All tables generated using **pandas `.to_latex()` method**:

### Basic Usage
```python
df.to_latex('output.tex', index=False)
```

### Advanced Formatting
```python
df.to_latex(
    float_format='{:.4f}'.format,  # 4 decimal places
    index=False,                   # No row indices
    escape=False                   # Custom LaTeX commands
)
```

### Custom Wrapper
```python
latex = "\\begin{table}[htbp]\n"
latex += "\\centering\n"
latex += "\\caption{My Table}\n"
latex += df.to_latex(index=False)
latex += "\n\\end{table}\n"

with open('table.tex', 'w') as f:
    f.write(latex)
```

---

## 📚 Key Parameters Reference

| Parameter | Purpose | Example |
|-----------|---------|---------|
| `index` | Include row numbers | `index=False` |
| `header` | Include column names | `header=True` |
| `escape` | Escape LaTeX chars | `escape=True` |
| `float_format` | Format numbers | `'{:.4f}'.format` |
| `columns` | Select columns | `['A', 'B', 'C']` |
| `multirow` | Merge cells | `multirow=True` |
| `multicolumn` | Group columns | `multicolumn=True` |

---

## ✅ File Verification

```bash
# View all generated files
ls -lh /workspaces/TSACP/reports/latex_tables/

# Output:
# -rw-r--r--  table_dataset_styled.tex          2.1K
# -rw-r--r--  table_summary_statistics.tex      399B
# -rw-r--r--  table_model_comparison.tex        704B
# -rw-r--r--  all_tables.tex                    13K
```

---

## 🔧 Customization

### Change Table Style
Edit `generate_latex_tables_styled.py`:
- Row color intensity: `\rowcolor[gray]{0.95}` → adjust 0.95 (0=black, 1=white)
- Font size: `\footnotesize` → change to `\small`, `\tiny`, etc.
- Column widths: Modify `{|l|l|r|r|r|}` format specifiers

### Change Number Formatting
In pandas formatting:
```python
# 4 decimals
float_format='{:.4f}'.format

# Percentages
float_format=lambda x: f'{x*100:.1f}%'

# Thousands separator
float_format=lambda x: f'{x:>10,.0f}'
```

### Change Columns Included
```python
df_subset = df[['Code', 'Disease', 'Time Points', 'Files']]
df_subset.to_latex('table.tex')
```

---

## 📖 Documentation Files

1. **LATEX_TABLES_GUIDE.md** (9.6 KB)
   - Complete integration guide for LaTeX projects
   - Preamble requirements with all packages
   - Common issues & solutions
   - Integration examples (minimal, academic, with references)

2. **QUICK_REFERENCE_CARD.py** (5-minute guide)
   - Quick examples with copy-paste code
   - Key parameters table
   - Common LaTeX coding snippets
   - Minimal working example template

3. **DATASET_ANALYSIS_README.md**
   - Dataset statistics overview
   - Usage instructions for analysis scripts
   - Disease listings and summaries

---

## 🎓 Learning Resources

### Included in This Project
- 4 style examples (Booktabs, Colors, Multicolumn, Landscape)
- 3 integration examples (minimal doc, academic paper, with references)
- Pandas `.to_latex()` quick reference
- Special characters escape guide
- Common issues troubleshooting

### External Resources
- [Pandas to_latex() Documentation](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_latex.html)
- [LaTeX Tables Wikibook](https://en.wikibooks.org/wiki/LaTeX/Tables)
- [Booktabs Package](https://ctan.org/pkg/booktabs)

---

## 🔍 Sample Generated Table Content

### Dataset Overview (from table_dataset_styled.tex)
```
Code    Disease                              Time Pts  Records   Files
────────────────────────────────────────────────────────────────────
CHAG    Doença de Chagas Aguda               626       145,224   54
CHIK    Febre de Chikungunya                 421       416,403   54
...     ...                                  ...       ...       ...
ZIKA    Zika Vírus                          714       2,485,632  45
────────────────────────────────────────────────────────────────────
Total: 27 diseases                                    9,337,203  1,449
```

### Model Comparison (from table_model_comparison.tex)
```
Model              MASE              CRPS
                 Mean      Std      Mean      Std
────────────────────────────────────────────
auto_arima       0.9409    0.2435   10.0178   27.0668
auto_ets         0.9396    0.1611   9.7756    26.8217
chronos-t5-base  0.8414    0.0777   6.5747    14.6339  ← BEST
moirai-base      3.2263    11.3607  6.3497    13.4643
```

---

## 🎯 Next Steps

1. **View generated tables**: Open `.tex` files in any text editor
2. **Test compilation**: Use provided minimal example
3. **Customize**: Modify colors, fonts, layout as needed
4. **Integrate**: Copy paths into your LaTeX project
5. **Compile**: Run `pdflatex` to generate PDF

---

## 📞 File Locations Summary

```
/workspaces/TSACP/reports/
├── latex_tables/                          # Generated .tex tables
│   ├── table_dataset_styled.tex
│   ├── table_summary_statistics.tex
│   ├── table_model_comparison.tex
│   └── all_tables.tex
├── generate_latex_tables_styled.py        # Main generator with colors
├── generate_latex_tables.py               # Comprehensive metrics
├── latex_table_gallery.py                 # Style gallery & examples
├── QUICK_REFERENCE_CARD.py                # 5-minute quick ref
├── LATEX_TABLES_GUIDE.md                  # Full integration guide
├── DATASET_ANALYSIS_README.md             # Dataset documentation
├── dataset_overview_simple.py             # CSV export tool
└── dataset_metrics_overview.py            # Metrics analysis
```

---

## ✨ Key Highlights

✅ **27 epidemiological diseases** with complete statistics
✅ **4 publication-ready LaTeX tables** with professional styling
✅ **3 generation scripts** for customization
✅ **Complete documentation** (2 markdown guides)
✅ **Quick reference card** for fast lookup
✅ **Style gallery** with 4 design options
✅ **Ready-to-use examples** for immediate integration
✅ **pandas `.to_latex()` fully documented** with examples

---

**Status**: ✅ Complete and Ready to Use
**Generated**: February 19, 2024
**Format**: LaTeX tables generated by pandas
