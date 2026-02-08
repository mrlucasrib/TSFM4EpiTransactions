import argparse

from data_extractor.sinan_extractor import SinanDataExtractor

def main():
    parser = argparse.ArgumentParser(description="SINAN Data Extractor")
    parser.add_argument('--path', type=str, required=False, help='Path to save the data')
    parser.add_argument('--disease-codes', type=str, nargs='+', required=False, help='List of disease codes to extract')
    parser.add_argument('--frequency', type=str, required=False, help='Frequency of data extraction (default: ME)')
    parser.add_argument('--max-consecutive-zeros', type=int, default=3, help='Maximum allowed consecutive zeros in a window (default: 3)')
    parser.add_argument('--min-window-size', type=int, default=24, help='Minimum window size in periods (default: 24)')

    args = parser.parse_args()

    extractor = SinanDataExtractor(
        path=args.path, 
        disease_codes=args.disease_codes, 
        frequency=args.frequency,
        max_consecutive_zeros=args.max_consecutive_zeros,
        min_window_size=args.min_window_size,
    )
    extractor.extract()

if __name__ == "__main__":
    main()