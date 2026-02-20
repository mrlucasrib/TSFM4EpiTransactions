#!/usr/bin/env python3
"""
Dataset and Metrics Overview Script
Analyzes the generated metrics and provides disease dataset information
Shows: Disease names, number of time points, prediction statistics
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import re
from typing import Dict, Set, Tuple

# Disease code to full name mapping (converted from user input)
DISEASE_NAMES = {
    'ACBI': 'Acidente de trabalho com material biológico',
    'ACGR': 'Acidente de trabalho',
    'ANIM': 'Acidente por Animais Peçonhentos',
    'ANTR': 'Atendimento Antirrabico',
    'BOTU': 'Botulismo',
    'CANC': 'Cancêr relacionado ao trabalho',
    'CHAG': 'Doença de Chagas Aguda',
    'CHIK': 'Febre de Chikungunya',
    'COLE': 'Cólera',
    'COQU': 'Coqueluche',
    'DENG': 'Dengue',
    'DERM': 'Dermatoses ocupacionais',
    'DIFT': 'Difteria',
    'ESQU': 'Esquistossomose',
    'EXAN': 'Doença exantemáticas',
    'FMAC': 'Febre Maculosa',
    'FTIF': 'Febre Tifóide',
    'HANS': 'Hanseníase',
    'HANT': 'Hantavirose',
    'HEPA': 'Hepatites Virais',
    'IEXO': 'Intoxicação Exógena',
    'INFL': 'Influenza Pandêmica',
    'LEIV': 'Leishmaniose Visceral',
    'LEPT': 'Leptospirose',
    'LERD': 'LER/Dort',
    'LTAN': 'Leishmaniose Tegumentar Americana',
    'MALA': 'Malária',
    'MENI': 'Meningite',
    'MENT': 'Transtornos mentais relacionados ao trabalho',
    'NTRA': 'Notificação de Tracoma',
    'PAIR': 'Perda auditiva por ruído relacionado ao trabalho',
    'PEST': 'Peste',
    'PFAN': 'Paralisia Flácida Aguda',
    'PNEU': 'Pneumoconioses realacionadas ao trabalho',
    'RAIV': 'Raiva',
    'SDTA': 'Surto Doenças Transmitidas por Alimentos',
    'SIFA': 'Sífilis Adquirida',
    'SIFC': 'Sífilis Congênita',
    'SIFG': 'Sífilis em Gestante',
    'SRC': 'Síndrome da Rubéola Congênia',
    'TETA': 'Tétano Acidental',
    'TETN': 'Tétano Neonatal',
    'TOXC': 'Toxoplasmose Congênita',
    'TOXG': 'Toxoplasmose Gestacional',
    'TRAC': 'Inquérito de Tracoma',
    'TUBE': 'Tuberculose',
    'VARC': 'Varicela',
    'VIOL': 'Violência doméstica, sexual e/ou outras violências',
    'ZIKA': 'Zika Vírus'
}

def extract_disease_code(filename: str) -> str:
    """Extract disease code from filename (e.g., 'CHAGBR' from 'CHAGBR_auto_arima_...')"""
    match = re.match(r'^([A-Z]+)BR_', filename)
    if match:
        code = match.group(1)
        if code in DISEASE_NAMES:
            return code
    return None

def count_timepoints_from_parquets(prediction_dir: Path) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Count number of time points and records for each disease from parquet files"""
    disease_timepoints = {}
    disease_records = defaultdict(int)
    
    parquet_files = list(prediction_dir.glob('*.parquet'))
    disease_files = defaultdict(list)
    
    # Group files by disease
    for pfile in parquet_files:
        disease = extract_disease_code(pfile.stem)
        if disease:
            disease_files[disease].append(pfile)
    
    # Count timepoints and records for each disease
    for disease, files in disease_files.items():
        if files and disease not in disease_timepoints:
            try:
                # Sample the first file to get timepoints
                df = pd.read_parquet(files[0])
                timepoints = len(df['datetime'].unique())
                disease_timepoints[disease] = timepoints
                
                # Count total records across all files for this disease
                for pfile in files:
                    df = pd.read_parquet(pfile)
                    disease_records[disease] += len(df)
            except Exception as e:
                disease_timepoints[disease] = 0
    
    return disease_timepoints, dict(disease_records)

def load_metrics(metrics_dir: Path) -> dict:
    """Load all available metrics"""
    metrics = {}
    
    metrics_dir = Path(metrics_dir)
    if not metrics_dir.exists():
        return metrics
    
    # Load database model aggregated metrics
    db_model_file = metrics_dir / 'database_model_aggregated.csv'
    if db_model_file.exists():
        metrics['database_model'] = pd.read_csv(db_model_file)
    
    # Load coverage metrics
    coverage_file = metrics_dir / 'coverage_by_model.csv'
    if coverage_file.exists():
        metrics['coverage'] = pd.read_csv(coverage_file)
    
    # Load CRPS metrics
    crps_file = metrics_dir / 'crps_multiindex.csv'
    if crps_file.exists():
        metrics['crps'] = pd.read_csv(crps_file)
        
    # Load MASE metrics
    mase_file = metrics_dir / 'mase_multiindex.csv'
    if mase_file.exists():
        metrics['mase'] = pd.read_csv(mase_file)
    
    return metrics

def print_dataset_overview():
    """Main function to print overview"""
    print("\n" + "=" * 100)
    print("DATASET AND METRICS OVERVIEW - EPIDEMIOLOGICAL TIME SERIES FORECASTING")
    print("=" * 100)
    
    # Define paths
    prediction_dir = Path('/workspaces/TSACP/artifacts_conformal/predictions/conformal')
    metrics_dir = Path('/workspaces/TSACP/reports/probabilistic')
    
    # Extract disease codes and get statistics
    print("\n1. DISEASE DATASET INFORMATION")
    print("-" * 100)
    
    parquet_files = list(prediction_dir.glob('*.parquet'))
    print(f"\nTotal prediction files found: {len(parquet_files)}")
    
    # Count timepoints and records
    timepoints_dict, records_dict = count_timepoints_from_parquets(prediction_dir)
    
    print(f"\nTotal unique diseases in dataset: {len(timepoints_dict)}")
    print("\n" + "-" * 100)
    print(f"{'Code':<8} {'Disease Name':<60} {'Time Points':<12} {'Pred Records':<15}")
    print("-" * 100)
    
    total_records = 0
    for disease_code in sorted(timepoints_dict.keys()):
        disease_name = DISEASE_NAMES.get(disease_code, 'Unknown')
        timepoints = timepoints_dict.get(disease_code, 0)
        records = records_dict.get(disease_code, 0)
        total_records += records
        
        # Truncate long disease names
        display_name = disease_name if len(disease_name) <= 60 else disease_name[:57] + "..."
        print(f"{disease_code:<8} {display_name:<60} {timepoints:<12} {records:<15}")
    
    print("-" * 100)
    print(f"{'TOTAL':<8} {'':<60} {'':<12} {total_records:<15}")
    
    # Load and summarize metrics
    print("\n\n2. PREDICTION METRICS SUMMARY")
    print("-" * 100)
    
    metrics = load_metrics(metrics_dir)
    
    if 'database_model' in metrics:
        df_metrics = metrics['database_model']
        print(f"\nDatabase-Model Metrics:")
        print(f"  Shape: {df_metrics.shape[0]} rows × {df_metrics.shape[1]} columns")
        print(f"  Metrics file: {metrics_dir / 'database_model_aggregated.csv'}")
        
        if not df_metrics.empty:
            # Show first few rows
            print(f"\n  Preview (first 5 rows):")
            print("  " + "-" * 96)
            for idx, row in df_metrics.head().iterrows():
                print(f"  {row.to_dict()}")
    
    if 'crps' in metrics:
        crps_df = metrics['crps']
        print(f"\nCRPS (Continuous Ranked Probability Score) Metrics:")
        print(f"  Shape: {crps_df.shape[0]} rows × {crps_df.shape[1]} columns")
        print(f"  File: {metrics_dir / 'crps_multiindex.csv'}")
        
        numeric_cols = crps_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            for col in numeric_cols[:3]:
                mean_val = crps_df[col].mean()
                std_val = crps_df[col].std()
                print(f"    {col}: μ={mean_val:.4f}, σ={std_val:.4f}")
    
    if 'coverage' in metrics:
        cov_df = metrics['coverage']
        print(f"\nCoverage Metrics:")
        print(f"  Shape: {cov_df.shape[0]} rows × {cov_df.shape[1]} columns")
        print(f"  File: {metrics_dir / 'coverage_by_model.csv'}")
        
        numeric_cols = cov_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            min_val = cov_df[numeric_cols[0]].min()
            max_val = cov_df[numeric_cols[0]].max()
            mean_val = cov_df[numeric_cols[0]].mean()
            print(f"    Coverage: min={min_val:.2%}, mean={mean_val:.2%}, max={max_val:.2%}")
    
    # List available metrics files
    print("\n\n3. AVAILABLE METRICS FILES")
    print("-" * 100)
    
    if metrics_dir.exists():
        metric_files = sorted(metrics_dir.glob('*'))
        print(f"\nLocation: {metrics_dir}\n")
        for f in metric_files:
            if f.is_file():
                size_mb = f.stat().st_size / (1024*1024)
                print(f"  • {f.name:<40} ({size_mb:.2f} MB)")
    
    print("\n" + "=" * 100)
    print("Report generated successfully!")
    print("=" * 100 + "\n")

if __name__ == '__main__':
    print_dataset_overview()

    print_dataset_overview()
