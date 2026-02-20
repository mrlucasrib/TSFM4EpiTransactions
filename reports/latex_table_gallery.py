#!/usr/bin/env python3
"""
LaTeX Table Gallery & Integration Guide
=======================================

This script demonstrates various LaTeX table styles that can be used with pandas
and provides examples of how to integrate them into your research documents.
"""

def show_gallery():
    """Display gallery of LaTeX table styles"""
    
    styles = {
        "Booktabs (Publication Quality)": {
            "code": """
\\begin{table}[htbp]
\\centering
\\caption{Your caption here}
\\label{tab:example}
\\begin{tabular}{lrr}
\\toprule
\\textbf{Item} & \\textbf{Value 1} & \\textbf{Value 2} \\\\
\\midrule
Row 1 & 10.5 & 20.3 \\\\
Row 2 & 15.2 & 25.8 \\\\
\\bottomrule
\\end{tabular}
\\end{table}
            """,
            "features": [
                "✓ No vertical lines (open design)",
                "✓ Heavy horizontal rules (top, middle, bottom)",
                "✓ Professional publication appearance",
                "✓ Requires: \\usepackage{booktabs}"
            ]
        },
        
        "Alternating Row Colors": {
            "code": """
\\begin{table}[htbp]
\\centering
\\caption{Dataset with highlighted rows}
\\label{tab:colored}
\\begin{tabular}{|l|r|r|}
\\hline
Item & Value 1 & Value 2 \\\\
\\hline\\hline
\\rowcolor[gray]{0.95} Row 1 & 10.5 & 20.3 \\\\
Row 2 & 15.2 & 25.8 \\\\
\\rowcolor[gray]{0.95} Row 3 & 12.1 & 22.4 \\\\
\\hline
\\end{tabular}
\\end{table}
            """,
            "features": [
                "✓ Improves readability",
                "✓ Subtle gray shading (0.95 = light)",
                "✓ Great for wide tables",
                "✓ Requires: \\usepackage{xcolor}"
            ]
        },
        
        "Multicolumn Headers": {
            "code": """
\\begin{table}[htbp]
\\centering
\\caption{Table with grouped columns}
\\label{tab:multicolumn}
\\begin{tabular}{|l|rr|rr|}
\\hline
\\textbf{Disease} & \\multicolumn{2}{c|}{\\textbf{MASE}} & \\multicolumn{2}{c|}{\\textbf{CRPS}} \\\\
\\cline{2-5}
& \\textbf{Mean} & \\textbf{Std} & \\textbf{Mean} & \\textbf{Std} \\\\
\\hline
CHAG & 0.94 & 0.24 & 10.02 & 27.07 \\\\
CHIK & 0.93 & 0.16 & 9.78 & 26.82 \\\\
\\hline
\\end{tabular}
\\end{table}
            """,
            "features": [
                "✓ Groups related metrics",
                "✓ Uses \\multicolumn{n}{format}{text}",
                "✓ \\cline{2-5} draws partial hlines",
                "✓ Improves table organization"
            ]
        },
        
        "Landscape Table": {
            "code": """
\\begin{landscape}
\\begin{table}[htbp]
\\centering
\\caption{Wide table requires landscape orientation}
\\label{tab:landscape}
\\small
\\begin{tabular}{|l|rrr|rrr|rrr|}
\\hline
Disease & \\multicolumn{3}{c|}{Model A} & \\multicolumn{3}{c|}{Model B} & \\multicolumn{3}{c|}{Model C} \\\\
\\hline
... & ... & ... & ... \\\\
\\hline
\\end{tabular}
\\end{table}
\\end{landscape}
            """,
            "features": [
                "✓ Rotates page 90°",
                "✓ Use for tables with many columns",
                "✓ \\small font reduces size",
                "✓ Requires: \\usepackage{pdflscape}"
            ]
        }
    }
    
    print("\n" + "="*80)
    print("LATEX TABLE STYLES GALLERY")
    print("="*80 + "\n")
    
    for style_name, details in styles.items():
        print(f"\n{'─'*80}")
        print(f"Style: {style_name}")
        print(f"{'─'*80}\n")
        print(details['code'])
        print("\nFeatures:")
        for feature in details['features']:
            print(f"  {feature}")
    
    return styles

def show_integration_examples():
    """Show integration examples in LaTeX documents"""
    
    examples = {
        "Minimal Document": """
% Minimal working example to include tables
\\documentclass{article}
\\usepackage{booktabs}
\\usepackage{xcolor}
\\usepackage{pdflscape}

\\begin{document}

\\section{Results}

% Include your table file
\\input{latex_tables/table_dataset_styled.tex}

\\input{latex_tables/table_summary_statistics.tex}

\\input{latex_tables/table_model_comparison.tex}

\\end{document}
        """,
        
        "Academic Paper": """
% Integration into a research paper (e.g., with IEEEtran)
\\documentclass[conference]{IEEEtran}
\\usepackage{booktabs}
\\usepackage{xcolor}
\\usepackage{makecell}

\\begin{document}

\\section{Experimental Results}
\\label{sec:results}

The dataset comprises {X} diseases with a total of {Y} records \\cite{our_paper}.
Table~\\ref{tab:dataset_colored} shows an overview of the dataset statistics.

\\input{../latex_tables/table_dataset_styled.tex}

Model performance is summarized in Table~\\ref{tab:model_summary}.

\\input{../latex_tables/table_model_comparison.tex}

\\end{document}
        """,
        
        "With References": """
% Including hyperref for better cross-references
\\documentclass{article}
\\usepackage{booktabs}
\\usepackage{xcolor}
\\usepackage{hyperref}

\\begin{document}

As seen in Table \\ref{tab:dataset_colored}, the dataset contains {count} 
diseases. Additional statistics are provided in Table \\ref{tab:summary_stats}.

\\input{latex_tables/table_dataset_styled.tex}

\\input{latex_tables/table_summary_statistics.tex}

The model performance comparison in Table \\ref{tab:model_summary} demonstrates 
that chronos-t5-base achieves the lowest mean MASE across diseases.

\\input{latex_tables/table_model_comparison.tex}

\\end{document}
        """
    }
    
    print("\n" + "="*80)
    print("INTEGRATION EXAMPLES")
    print("="*80 + "\n")
    
    for example_name, code in examples.items():
        print(f"\n{example_name}:")
        print("─" * 80)
        print(code)
    
    return examples

def show_pandas_to_latex_reference():
    """Show pandas .to_latex() usage reference"""
    
    reference = """
╔════════════════════════════════════════════════════════════════════════════╗
║           PANDAS DataFrame.to_latex() QUICK REFERENCE                      ║
╚════════════════════════════════════════════════════════════════════════════╝

SYNTAX:
    df.to_latex(buf=None, columns=None, col_space=None, header=True, 
                index=True, index_names=True, startrow=0, startcol=0, 
                longtable=False, escape=True, float_format=None, sparsify=None, 
                maxrows=None, maxcols=None, multirow=False, multicolumn=False,
                multicolumn_format='l', decimal='.')

KEY PARAMETERS:

1. buf
   - Output path or buffer
   - Example: df.to_latex('output.tex')

2. columns
   - List of columns to include
   - Example: df.to_latex(columns=['A', 'B', 'C'])

3. index
   - Include row indices (True/False)
   - Example: df.to_latex(index=False)

4. header
   - Include column names (True/False)
   - Example: df.to_latex(header=True)

5. escape
   - Escape LaTeX special chars (True/False)
   - Example: df.to_latex(escape=False) for custom LaTeX

6. float_format
   - Format numeric columns
   - Example: df.to_latex(float_format='{:.4f}'.format)
   - Example: df.to_latex(float_format=lambda x: f'{x:.2f}')

7. longtable
   - Use longtable environment for long tables
   - Example: df.to_latex(longtable=True)

8. multirow/multicolumn
   - Support merged cells
   - Example: df.to_latex(multirow=True, multicolumn=True)

9. caption/label
   - Add table caption and label
   - Example in return string handling (added manually in wrapper)

10. decimal
    - Decimal separator character
    - Example: df.to_latex(decimal=',') for European format

═════════════════════════════════════════════════════════════════════════════

COMMON PATTERNS:

A) Basic export
   df.to_latex('table.tex', index=False)

B) Formatted floats
   df.to_latex(float_format='{:.4f}'.format)

C) Custom formatting with lambda
   df.to_latex(float_format=lambda x: f'{x:>10.2f}')

D) Percentage formatting
   df.to_latex(float_format=lambda x: f'{x*100:.1f}%')

E) Export with environment wrapper
   latex = "\\\\begin{table}[htbp]\\n\\\\centering\\n"
   latex += df.to_latex(index=False, escape=False)
   latex += "\\\\end{table}"
   with open('table.tex', 'w') as f:
       f.write(latex)

F) With thousands separator
   df['Values'] = df['Values'].apply(lambda x: f'{x:,.0f}')
   df.to_latex('table.tex')

═════════════════════════════════════════════════════════════════════════════

SPECIAL CHARACTERS & ESCAPING:

Character    Latex Code    Use Case
   _              \\_         In text
   %              \\%         Percentage signs
   &              \\&         Column separator
   #              \\#         Parameters
   {              \\{         Braces
   }              \\}         Braces
   ~             \\textasciitilde   Tilde
   ^             \\textasciicircum   Caret

ESCAPE MODES:
- escape=True   (default): Escapes &, %, _, #, {, } automatically
- escape=False:  No escaping (use for custom LaTeX commands)

═════════════════════════════════════════════════════════════════════════════

STYLE ENHANCEMENT EXAMPLES:

1. Bold column names:
   df.columns = [f'\\\\textbf{{{col}}}' for col in df.columns]
   df.to_latex(escape=False)

2. Colored cells:
   df.to_latex() + add \\\\cellcolor{color} manually

3. Truncated long names:
   df['Name'] = df['Name'].apply(lambda x: x[:30] + '...' if len(x) > 30 else x)
   df.to_latex()

4. Alignment specification:
   df.to_latex(formatters={'col': '>10s'.format})  # Right-aligned

═════════════════════════════════════════════════════════════════════════════
"""
    
    print(reference)
    return reference

if __name__ == '__main__':
    show_gallery()
    show_integration_examples()
    show_pandas_to_latex_reference()
    
    print("\n" + "="*80)
    print("Generated tables locations:")
    print("="*80)
    print("\nTable files:")
    print("  • /workspaces/TSACP/reports/latex_tables/table_dataset_styled.tex")
    print("  • /workspaces/TSACP/reports/latex_tables/table_summary_statistics.tex")
    print("  • /workspaces/TSACP/reports/latex_tables/table_model_comparison.tex")
    print("  • /workspaces/TSACP/reports/latex_tables/all_tables.tex (combined)")
    print("\nUsage: Include in your LaTeX document with:")
    print("  \\input{latex_tables/table_dataset_styled.tex}")
    print("\nRequired packages in preamble:")
    print("  \\usepackage{booktabs}  % For professional tables")
    print("  \\usepackage{xcolor}    % For row colors")
    print("  \\usepackage{pdflscape} % For landscape tables")
    print("\n" + "="*80 + "\n")
