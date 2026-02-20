#!/usr/bin/env python3
"""
Generate LaTeX tables from dataset and metrics using pandas
Creates publication-ready tables for epidemiological forecasting analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import re

# Disease mapping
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
    """Extract disease code from filename"""
    match = re.match(r'^([A-Z]+)BR_', filename)
    if match:
        code = match.group(1)
        if code in DISEASE_NAMES:
            return code
    return None

def create_dataset_table():
    """Create a LaTeX table for dataset overview"""
    prediction_dir = Path('/workspaces/TSACP/artifacts_conformal/predictions/conformal')
    parquet_files = list(prediction_dir.glob('*.parquet'))
    
    disease_info = defaultdict(lambda: {'files': 0, 'records': 0, 'timepoints': None})
    
    # Aggregate statistics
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
    
    # Create DataFrame
    data = []
    for code in sorted(disease_info.keys()):
        info = disease_info[code]
        data.append({
            'Code': code,
            'Disease': DISEASE_NAMES.get(code, 'Unknown'),
            'Time Points': info['timepoints'] or 0
        })
    
    df = pd.DataFrame(data)
    
    # Create LaTeX table
    latex = "\\begin{table}[htbp]\n"
    latex += "\\centering\n"
    latex += "\\caption{Dataset overview: Disease codes, names, and time points.}\n"
    latex += "\\label{tab:dataset_overview}\n"
    latex += "\\small\n"
    
    # Generate LaTeX with proper formatting
    df_latex = df.to_latex(index=False, escape=False)
    
    latex += df_latex
    latex += "\\end{table}\n"
    
    return latex, df

def create_metrics_table():
    """Create a LaTeX table for metrics summary"""
    metrics_dir = Path('/workspaces/TSACP/reports/probabilistic')
    
    # Load database-model metrics
    db_model_file = metrics_dir / 'database_model_aggregated.csv'
    if not db_model_file.exists():
        return None, None
    
    df = pd.read_csv(db_model_file)
    
    # Rename columns for better display
    df = df.rename(columns={
        'database': 'Database',
        'model': 'Model',
        'n_total': 'Total',
        'n_items': 'Items',
        'MASE_mean': 'MASE',
        'CRPS_mean': 'CRPS'
    })
    
    # Format numeric columns with 4 decimal places
    numeric_cols = ['MASE', 'CRPS']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].round(4)
    
    # Create LaTeX table
    latex = "\\begin{table}[htbp]\n"
    latex += "\\centering\n"
    latex += "\\caption{Model performance metrics: MASE and CRPS scores by disease and model.}\n"
    latex += "\\label{tab:model_metrics}\n"
    latex += "\\small\n"
    
    df_latex = df.to_latex(index=False, escape=False)
    
    latex += df_latex
    latex += "\\end{table}\n"
    
    return latex, df

def create_coverage_table():
    """Create a LaTeX table for coverage metrics"""
    metrics_dir = Path('/workspaces/TSACP/reports/probabilistic')
    
    coverage_file = metrics_dir / 'coverage_by_model.csv'
    if not coverage_file.exists():
        return None, None
    
    df = pd.read_csv(coverage_file)
    
    # Keep original dataframe for statistics
    df_orig = df.copy()
    
    # Format percentage columns
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = (df[col] * 100).round(2)
    
    # Create LaTeX table
    latex = "\\begin{table}[htbp]\n"
    latex += "\\centering\n"
    latex += "\\caption{Prediction interval coverage rates (\\%) by model.}\n"
    latex += "\\label{tab:coverage}\n"
    
    df_latex = df.to_latex(index=False, escape=False)
    
    latex += df_latex
    latex += "\\end{table}\n"
    
    return latex, df_orig

def generate_all_tables():
    """Generate all LaTeX tables"""
    output_dir = Path('/workspaces/TSACP/reports/latex_tables')
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "="*80)
    print("GENERATING LATEX TABLES WITH PANDAS")
    print("="*80 + "\n")
    
    # 1. Dataset overview table
    print("[1/3] Creating dataset overview table...")
    latex_dataset, df_dataset = create_dataset_table()
    
    if latex_dataset:
        dataset_file = output_dir / 'table_dataset_overview.tex'
        with open(dataset_file, 'w', encoding='utf-8') as f:
            f.write(latex_dataset)
        print(f"✓ Saved: {dataset_file}")
        print(f"  • Diseases: {len(df_dataset)}")
        print(f"  • Time points range: {df_dataset['Time Points'].min()} - {df_dataset['Time Points'].max()}")
    
    # 2. Metrics table
    print("\n[2/3] Creating model metrics table...")
    latex_metrics, df_metrics = create_metrics_table()
    
    if latex_metrics:
        metrics_file = output_dir / 'table_model_metrics.tex'
        with open(metrics_file, 'w', encoding='utf-8') as f:
            f.write(latex_metrics)
        print(f"✓ Saved: {metrics_file}")
        if df_metrics is not None:
            print(f"  • Models: {df_metrics['Model'].nunique()}")
            print(f"  • Databases: {df_metrics['Database'].nunique()}")
            print(f"  • MASE range: {df_metrics['MASE'].min():.4f} - {df_metrics['MASE'].max():.4f}")
            print(f"  • CRPS range: {df_metrics['CRPS'].min():.4f} - {df_metrics['CRPS'].max():.4f}")
    
    # 3. Coverage table
    print("\n[3/3] Creating coverage metrics table...")
    latex_coverage, df_coverage = create_coverage_table()
    
    if latex_coverage:
        coverage_file = output_dir / 'table_coverage_metrics.tex'
        with open(coverage_file, 'w', encoding='utf-8') as f:
            f.write(latex_coverage)
        print(f"✓ Saved: {coverage_file}")
        if df_coverage is not None:
            numeric_cols = df_coverage.select_dtypes(include=[np.number]).columns
            all_values = df_coverage[numeric_cols].values.flatten()
            print(f"  • Coverage range: {all_values.min():.2f}% - {all_values.max():.2f}%")
    
    # Create a combined document
    print("\n[4/4] Creating combined LaTeX document...")
    combined_file = output_dir / 'all_tables.tex'
    
    with open(combined_file, 'w', encoding='utf-8') as f:
        f.write("% LaTeX tables for epidemiological forecasting analysis\n")
        f.write("% Generated with pandas to_latex()\n\n")
        
        if latex_dataset:
            f.write(latex_dataset)
            f.write("\n\n")
        
        if latex_metrics:
            f.write(latex_metrics)
            f.write("\n\n")
        
        if latex_coverage:
            f.write(latex_coverage)
    
    print(f"✓ Saved: {combined_file}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\nOutput directory: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  • table_dataset_overview.tex    - Dataset statistics")
    print(f"  • table_model_metrics.tex        - Model performance metrics")
    print(f"  • table_coverage_metrics.tex     - Coverage rates")
    print(f"  • all_tables.tex                 - Combined document")
    
    print("\n" + "="*80)
    print("USAGE IN LaTeX DOCUMENT:")
    print("="*80)
    print("""
\\documentclass{article}
\\usepackage{booktabs}

\\begin{document}

\\input{table_dataset_overview.tex}
\\input{table_model_metrics.tex}
\\input{table_coverage_metrics.tex}

\\end{document}
""")
    print("="*80 + "\n")

if __name__ == '__main__':
    generate_all_tables()
