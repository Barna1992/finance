"""
Script per scaricare dati storici
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.data_manager import DataManager
from config.trading_config import ASSET_UNIVERSE
import argparse

def main():
    """Scarica dati per gli asset configurati"""
    parser = argparse.ArgumentParser(description='Download financial data')
    parser.add_argument('--symbols', nargs='+', help='Symbols to download')
    parser.add_argument('--start', default='2020-01-01', help='Start date')
    parser.add_argument('--end', default='2024-01-01', help='End date')
    parser.add_argument('--category', choices=['stocks', 'etfs', 'crypto', 'all'], 
                       default='stocks', help='Asset category')
    
    args = parser.parse_args()
    
    # Determina simboli da scaricare
    if args.symbols:
        symbols = args.symbols
    elif args.category == 'all':
        symbols = []
        for category_symbols in ASSET_UNIVERSE.values():
            symbols.extend(category_symbols)
    else:
        symbols = ASSET_UNIVERSE[args.category]
    
    print(f"📊 Downloading data for {len(symbols)} symbols:")
    print(f"   Symbols: {symbols}")
    print(f"   Period: {args.start} to {args.end}")
    
    # Download data
    data_manager = DataManager()
    data = data_manager.download_data(symbols, args.start, args.end)
    
    print(f"\n✅ Download completed!")
    print(f"   Successfully downloaded: {len(data)} assets")
    
    # Show summary
    for symbol, df in data.items():
        print(f"   {symbol}: {len(df)} days, latest: {df.index[-1].date()}")

if __name__ == "__main__":
    main()