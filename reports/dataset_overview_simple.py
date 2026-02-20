#!/usr/bin/env python3
"""
Dataset Metrics Overview - Simpler Version with CSV Export
Analyzes disease dataset with time points count and prediction metrics
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import re
import csv

# Disease mapping
DISEASE_NAMES = {
    'CHAG': 'Doença de Chagas Aguda',
    'CHIK': 'Febre de Chikungunya',
    'COQU': 'Coqueluche',
    'DERM': 'Dermatoses ocupacionais',
    'ESQU': 'Esquistossomose',
    'EXAN': 'Doença exantemáticas',
    'FMAC': 'Febre Maculosa',
    'FTIF': 'Febre Tifóide',
    'HANS': 'Hanseníase',
    'HEPA': 'Hepatites Virais',
    'LEIV': 'Leishmaniose Visceral',
    'LERD': 'LER/Dort',
    'LTAN': 'Leishmaniose Tegumentar Americana',
    'MALA': 'Malária',
    'MENI': 'Meningite',
    'NTRA': 'Notificação de Tracoma',
    'PFAN': 'Paralisia Flácida Aguda',
    'PNEU': 'Pneumoconioses realacionadas ao trabalho',
    'SDTA': 'Surto Doenças Transmitidas por Alimentos',
    'SIFA': 'Sífilis Adquirida',
    'SIFC': 'Sífilis Congênita',
    'SIFG': 'Sífilis em Gestante',
    'TOXC': 'Toxoplasmose Congênita',
    'TOXG': 'Toxoplasmose Gestacional',
    'TRAC': 'Inquérito de Tracoma',
    'VARC': 'Varicela',
    'ZIKA': 'Zika Vírus'
}

def extract_disease_code(filename: str):
    """Extract disease code from filename"""
    match = re.match(r'^([A-Z]+)BR_', filename)
    if match:
        code = match.group(1)
        if code in DISEASE_NAMES:
            return code
    return None

def get_disease_stats():
    """Calculate statistics for each disease"""
    prediction_dir = Path('/workspaces/TSACP/artifacts_conformal/predictions/conformal')
    parquet_files = list(prediction_dir.glob('*.parquet'))
    
    disease_info = defaultdict(lambda: {'files': 0, 'records': 0, 'timepoints': None})
    
    # Group files by disease and count
    for pfile in parquet_files:
        disease = extract_disease_code(pfile.stem)
        if disease:
            disease_info[disease]['files'] += 1
            try:
                df = pd.read_parquet(pfile)
                disease_info[disease]['records'] += len(df)
                
                # Get timepoints from first file of each disease
                if disease_info[disease]['timepoints'] is None:
                    disease_info[disease]['timepoints'] = len(df['datetime'].unique())
            except:
                pass
    
    return disease_info

def export_to_csv():
    """Export disease statistics to CSV"""
    disease_info = get_disease_stats()
    output_file = Path('/workspaces/TSACP/reports/disease_dataset_overview.csv')
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Disease Code', 'Disease Name (Portuguese)', 'Time Points', 'Total Records', 'Prediction Files'])
        
        total_records = 0
        for code in sorted(disease_info.keys()):
            info = disease_info[code]
            writer.writerow([
                code,
                DISEASE_NAMES.get(code, 'Unknown'),
                info['timepoints'] or 0,
                info['records'],
                info['files']
            ])
            total_records += info['records']
        
        # Summary row
        writer.writerow(['TOTAL', '', '', total_records, sum(d['files'] for d in disease_info.values())])
    
    return output_file

def print_summary():
    """Print summary to console"""
    disease_info = get_disease_stats()
    
    print("\n" + "="*90)
    print("DATASET OVERVIEW - EPIDEMIOLOGICAL TIME SERIES FORECASTING")
    print("="*90)
    print("\nDiseases in Dataset with Time Point Counts:\n")
    print(f"{'Code':<8} {'Disease Name':<55} {'Time Points':<15} {'Records':<10}")
    print("-"*90)
    
    total_records = 0
    for code in sorted(disease_info.keys()):
        info = disease_info[code]
        timepoints = info['timepoints'] or 0
        total_records += info['records']
        
        # Truncate long names
        disease_name = DISEASE_NAMES.get(code, 'Unknown')
        display_name = disease_name if len(disease_name) <= 55 else disease_name[:52] + "..."
        
        print(f"{code:<8} {display_name:<55} {timepoints:<15} {info['records']:<10}")
    
    print("-"*90)
    print(f"{'TOTAL':<8} {'':<55} {'':<15} {total_records:<10}")
    print("\n" + "="*90)
    print(f"\nDataset Summary:")
    print(f"  • Total unique diseases: {len(disease_info)}")
    print(f"  • Total prediction records: {total_records:,}")
    print(f"  • Total prediction files: {sum(d['files'] for d in disease_info.values())}")
    print(f"  • Average time points per disease: {np.mean([d['timepoints'] for d in disease_info.values() if d['timepoints']]):.0f}")
    print(f"  • Min time points: {min([d['timepoints'] for d in disease_info.values() if d['timepoints']])}")
    print(f"  • Max time points: {max([d['timepoints'] for d in disease_info.values() if d['timepoints']])}")
    print("\n" + "="*90)
    
    return disease_info

if __name__ == '__main__':
    print_summary()
    
    # Export to CSV
    csv_file = export_to_csv()
    print(f"\n✓ CSV export saved to: {csv_file}\n")
