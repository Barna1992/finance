import yfinance as yf
import pandas as pd
import os
from pathlib import Path
import pickle
from datetime import datetime, timedelta

class DataManager:
    """
    Gestisce download, storage e accesso ai dati finanziari - VERSIONE CORRETTA
    """
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Crea cartelle se non esistono
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def download_data(self, symbols, start_date, end_date, force_update=False):
        """
        Scarica dati da Yahoo Finance con caching - VERSIONE CORRETTA
        """
        if isinstance(symbols, str):
            symbols = [symbols]
        
        data = {}
        
        for symbol in symbols:
            file_path = self.raw_dir / f"{symbol}_{start_date}_{end_date}.pkl"
            
            # Controlla se file esiste e non è vecchio
            if file_path.exists() and not force_update:
                if (datetime.now() - datetime.fromtimestamp(file_path.stat().st_mtime)).days < 1:
                    print(f"📁 Loading cached data for {symbol}")
                    with open(file_path, 'rb') as f:
                        cached_data = pickle.load(f)
                        # Fix cached data se ha colonne multi-level
                        cached_data = self._fix_column_format(cached_data, symbol)
                        data[symbol] = cached_data
                    continue
            
            # Scarica nuovi dati
            try:
                print(f"📊 Downloading {symbol} from {start_date} to {end_date}")
                
                # Download con parametri corretti
                df = yf.download(
                    symbol, 
                    start=start_date, 
                    end=end_date, 
                    progress=False,
                    auto_adjust=True,
                    prepost=False,
                    threads=False  # Evita problemi multi-threading
                )
                
                if df.empty:
                    print(f"❌ No data found for {symbol}")
                    continue
                
                # Fix del formato colonne
                df = self._fix_column_format(df, symbol)
                
                # Verifica che abbiamo le colonne necessarie
                expected_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                for col in expected_columns:
                    if col not in df.columns:
                        if col == 'Volume':
                            df[col] = 1000000  # Volume di default
                        else:
                            df[col] = df['Close']  # Usa Close come fallback
                
                # Riordina colonne
                df = df[expected_columns]
                
                # Pulisci dati
                df = df.dropna()
                
                if not df.empty:
                    # Salva cache
                    with open(file_path, 'wb') as f:
                        pickle.dump(df, f)
                    
                    data[symbol] = df
                    print(f"✅ Downloaded {len(df)} days for {symbol}")
                else:
                    print(f"❌ No valid data after cleaning for {symbol}")
                    
            except Exception as e:
                print(f"❌ Error downloading {symbol}: {e}")
        
        return data
    
    def _fix_column_format(self, df, symbol):
        """
        Fix del formato colonne per evitare problemi multi-level
        """
        # Controlla se abbiamo colonne multi-level
        if isinstance(df.columns, pd.MultiIndex):
            print(f"🔧 Fixing multi-level columns for {symbol}")
            
            # Prendi solo il primo livello (nome colonna)
            new_columns = []
            for col in df.columns:
                if isinstance(col, tuple):
                    new_columns.append(col[0])  # Prendi solo il nome (es. 'Close' da ('Close', 'AAPL'))
                else:
                    new_columns.append(col)
            
            df.columns = new_columns
        
        # Controlla se le colonne hanno ancora il formato tuple-like
        elif any('(' in str(col) and ')' in str(col) for col in df.columns):
            print(f"🔧 Fixing tuple-like column names for {symbol}")
            
            # Fix per colonne tipo "('Close', 'AAPL')"
            new_columns = []
            for col in df.columns:
                col_str = str(col)
                if col_str.startswith('(') and col_str.endswith(')'):
                    # Estrai il primo elemento della tupla
                    parts = col_str.strip('()').split(',')
                    if len(parts) >= 1:
                        clean_name = parts[0].strip().strip("'").strip('"')
                        new_columns.append(clean_name)
                    else:
                        new_columns.append(col)
                else:
                    new_columns.append(col)
            
            df.columns = new_columns
        
        # Assicurati che le colonne siano stringhe semplici
        df.columns = [str(col).replace("'", "").replace('"', '') for col in df.columns]
        
        print(f"📊 Final columns for {symbol}: {list(df.columns)}")
        
        return df
    
    def get_latest_data(self, symbols, days=365):
        """
        Ottieni dati più recenti
        """
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        return self.download_data(symbols, start_date, end_date)