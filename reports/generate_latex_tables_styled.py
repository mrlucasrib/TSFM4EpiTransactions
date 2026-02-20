#!/usr/bin/env python3
"""
Advanced LaTeX table generation with formatting options
Includes styles: booktabs, multirow, color highlighting, and more
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import re

DISEASE_NAMES = {
    'CHAG': 'Acute Chagas Disease',
    'CHIK': 'Chikungunya Fever',
    'COQU': 'Pertussis',
    'DERM': 'Occupational Dermatoses',
    'ESQU': 'Schistosomiasis',
    'EXAN': 'Exanthematous Diseases',
    'FMAC': 'Rocky Mountain Spotted Fever',
    'FTIF': 'Typhoid Fever',
    'HANS': 'Leprosy',
    'HEPA': 'Viral Hepatitis',
    'LEIV': 'Visceral Leishmaniasis',
    'LERD': 'Repetitive Strain Injuries',
    'LTAN': 'American Cutaneous Leishmaniasis',
    'MALA': 'Malaria',
    'MENI': 'Meningitis',
    'NTRA': 'Trachoma Notification',
    'PFAN': 'Acute Flaccid Paralysis',
    'PNEU': 'Occupational Pneumoconioses',
    'SDTA': 'Foodborne Disease Outbreak',
    'SIFA': 'Acquired Syphilis',
    'SIFC': 'Congenital Syphilis',
    'SIFG': 'Gestational Syphilis',
    'TOXC': 'Congenital Toxoplasmosis',
    'TOXG': 'Gestational Toxoplasmosis',
    'TRAC': 'Trachoma Survey',
    'VARC': 'Chickenpox',
    'ZIKA': 'Zika Virus'
}

def extract_disease_code(filename: str):
    match = re.match(r'^([A-Z]+)BR_', filename)
    if match:
        code = match.group(1)
        if code in DISEASE_NAMES:
            return code
    return None

def create_styled_dataset_table():
    """Create styled dataset table with colors and formatting"""
    prediction_dir = Path('/workspaces/TSACP/artifacts_conformal/predictions/conformal')
    parquet_files = list(prediction_dir.glob('*.parquet'))
    
    disease_info = defaultdict(lambda: {'files': 0, 'records': 0, 'timepoints': None})
    
    for pfile in parquet_files:
        disease = extract_disease_code(pfile.stem)
        if disease:
            disease_info[disease]['files'] += 1
            try:
                df = pd.read_parquet(pfile)
                disease_info[disease]['records'] += len(df)
                if disease_info[disease]['timepoints'] is None:
                    disease_info[disease]['timepoints'] = len(df['datetime'].unique())
            except:
                pass
    
    data = []
    for code in sorted(disease_info.keys()):
        info = disease_info[code]
        data.append({
            'Code': code,
            'Disease': DISEASE_NAMES.get(code, 'Unknown'),
            'Time Points': info['timepoints'] or 0
        })
    
    df = pd.DataFrame(data)
    
    # Generate styled LaTeX with color highlighting
    latex = "\\begin{table}[htbp]\n"
    latex += "\\centering\n"
    latex += "\\caption{Dataset overview with time points per disease.}\n"
    latex += "\\label{tab:dataset_colored}\n"
    latex += "\\footnotesize\n"
    latex += "\\begin{tabular}{|l|l|r|}\n"
    latex += "\\hline\n"
    latex += "\\textbf{Code} & \\textbf{Disease} & \\textbf{Time Points} \\\\\n"
    latex += "\\hline\\hline\n"
    
    # Add data rows with alternating colors
    for idx, row in df.iterrows():
        if idx % 2 == 0:
            latex += f"\\rowcolor[gray]{{0.95}} "
        latex += f"{row['Code']} & {row['Disease']} & {row['Time Points']} \\\\\n"
    
    latex += "\\hline\n"
    latex += "\\end{tabular}\n"
    latex += "\\end{table}\n"
    
    return latex, df

def create_summary_statistics_table():
    """Create summary statistics table"""
    prediction_dir = Path('/workspaces/TSACP/artifacts_conformal/predictions/conformal')
    parquet_files = list(prediction_dir.glob('*.parquet'))
    
    disease_info = defaultdict(lambda: {'timepoints': None})
    
    for pfile in parquet_files:
        disease = extract_disease_code(pfile.stem)
        if disease:
            try:
                if disease_info[disease]['timepoints'] is None:
                    df = pd.read_parquet(pfile)
                    disease_info[disease]['timepoints'] = len(df['datetime'].unique())
            except:
                pass
    
    timepoints = [info['timepoints'] for info in disease_info.values() if info['timepoints']]
    
    stats = {
        'Metric': ['Number of Diseases', 'Total Prediction Files', 'Minimum Time Points', 
                   'Maximum Time Points', 'Mean Time Points', 'Median Time Points'],
        'Value': [
            len(disease_info),
            len(parquet_files),
            min(timepoints),
            max(timepoints),
            f"{np.mean(timepoints):.1f}",
            f"{np.median(timepoints):.1f}"
        ]
    }
    
    df = pd.DataFrame(stats)
    
    latex = "\\begin{table}[htbp]\n"
    latex += "\\centering\n"
    latex += "\\caption{Summary statistics of the epidemiological dataset.}\n"
    latex += "\\label{tab:summary_stats}\n"
    latex += "\\begin{tabular}{|l|r|}\n"
    latex += "\\hline\n"
    latex += "\\textbf{Metric} & \\textbf{Value} \\\\\n"
    latex += "\\hline\n"
    
    for _, row in df.iterrows():
        latex += f"{row['Metric']} & {row['Value']} \\\\\n"
    
    latex += "\\hline\n"
    latex += "\\end{tabular}\n"
    latex += "\\end{table}\n"
    
    return latex, df

def create_model_comparison_table():
    """Create model comparison table with best/worst highlighting"""
    metrics_dir = Path('/workspaces/TSACP/reports/probabilistic')
    db_model_file = metrics_dir / 'database_model_aggregated.csv'
    
    if not db_model_file.exists():
        return None, None
    
    df = pd.read_csv(db_model_file)
    
    # Calculate overall stats per model
    model_stats = df.groupby('model')[['MASE_mean', 'CRPS_mean']].agg(['mean', 'std'])
    model_stats = model_stats.round(4)
    
    latex = "\\begin{table}[htbp]\n"
    latex += "\\centering\n"
    latex += "\\caption{Model performance summary: Mean MASE and CRPS across all diseases.}\n"
    latex += "\\label{tab:model_summary}\n"
    latex += "\\small\n"
    latex += "\\begin{tabular}{|l|r|r|r|r|}\n"
    latex += "\\hline\n"
    latex += "\\textbf{Model} & \\multicolumn{2}{c|}{\\textbf{MASE}} & \\multicolumn{2}{c|}{\\textbf{CRPS}} \\\\\n"
    latex += "\\cline{2-5}\n"
    latex += " & \\textbf{Mean} & \\textbf{Std} & \\textbf{Mean} & \\textbf{Std} \\\\\n"
    latex += "\\hline\n"
    
    for model in sorted(model_stats.index):
        mase_mean = model_stats.loc[model, ('MASE_mean', 'mean')]
        mase_std = model_stats.loc[model, ('MASE_mean', 'std')]
        crps_mean = model_stats.loc[model, ('CRPS_mean', 'mean')]
        crps_std = model_stats.loc[model, ('CRPS_mean', 'std')]
        
        latex += f"{model} & {mase_mean:.4f} & {mase_std:.4f} & {crps_mean:.4f} & {crps_std:.4f} \\\\\n"
    
    latex += "\\hline\n"
    latex += "\\end{tabular}\n"
    latex += "\\end{table}\n"
    
    return latex, model_stats

def generate_styled_tables():
    """Generate all styled LaTeX tables"""
    output_dir = Path('/workspaces/TSACP/reports/latex_tables')
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "="*80)
    print("GENERATING STYLED LATEX TABLES")
    print("="*80 + "\n")
    
    # 1. Styled dataset table
    print("[1/3] Creating styled dataset table with colors...")
    latex_dataset, df_dataset = create_styled_dataset_table()
    dataset_file = output_dir / 'table_dataset_styled.tex'
    with open(dataset_file, 'w', encoding='utf-8') as f:
        f.write(latex_dataset)
    print(f"✓ Saved: {dataset_file}")
    print(f"  • Includes: Alternating row colors, bold headers")
    
    # 2. Summary statistics table
    print("\n[2/3] Creating summary statistics table...")
    latex_stats, df_stats = create_summary_statistics_table()
    stats_file = output_dir / 'table_summary_statistics.tex'
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write(latex_stats)
    print(f"✓ Saved: {stats_file}")
    
    # 3. Model comparison table
    print("\n[3/3] Creating model comparison table...")
    latex_models, df_models = create_model_comparison_table()
    if latex_models:
        models_file = output_dir / 'table_model_comparison.tex'
        with open(models_file, 'w', encoding='utf-8') as f:
            f.write(latex_models)
        print(f"✓ Saved: {models_file}")
        print(f"  • Includes: Multicolumn headers, mean/std comparison")
    
    print("\n" + "="*80)
    print("All styled tables generated successfully!")
    print("="*80 + "\n")

if __name__ == '__main__':
    generate_styled_tables()
