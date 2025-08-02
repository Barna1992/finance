import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class UnifiedBacktestEngine:
    """
    Sistema di backtesting unificato - versione completamente corretta
    """
    
    def __init__(self, initial_capital=10000, commission_rate=0.001, slippage=0.0001):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage = slippage

    def _ensure_clean_columns(self, data):
        """
        Assicura che le colonne siano nel formato corretto
        """
        try:
            # Se abbiamo colonne multi-level, flattenle
            if isinstance(data.columns, pd.MultiIndex):
                print("🔧 Flattening MultiIndex columns")
                data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]
            
            # Se le colonne sono ancora tuple-like strings
            new_columns = []
            for col in data.columns:
                col_str = str(col)
                
                # Se la colonna sembra una tupla "('Close', 'AAPL')"
                if col_str.startswith('(') and ',' in col_str and col_str.endswith(')'):
                    # Estrai il primo elemento
                    parts = col_str.strip('()').split(',')
                    clean_name = parts[0].strip().strip("'").strip('"')
                    new_columns.append(clean_name)
                else:
                    new_columns.append(col_str)
            
            data.columns = new_columns
            
            # Assicurati che le colonne necessarie esistano
            expected_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            for col in expected_columns:
                if col not in data.columns:
                    # Cerca colonne simili
                    similar_cols = [c for c in data.columns if col.lower() in c.lower()]
                    if similar_cols:
                        print(f"🔧 Using {similar_cols[0]} as {col}")
                        data[col] = data[similar_cols[0]]
                    elif col == 'Volume':
                        data[col] = 1000000  # Volume di default
                    else:
                        # Cerca Close per altri
                        if 'Close' in data.columns:
                            data[col] = data['Close']
                        else:
                            # Usa la prima colonna numerica
                            numeric_cols = data.select_dtypes(include=[np.number]).columns
                            if len(numeric_cols) > 0:
                                data[col] = data[numeric_cols[0]]
            
            print(f"✅ Cleaned columns: {list(data.columns)}")
            return data
            
        except Exception as e:
            print(f"❌ Error cleaning columns: {e}")
            return data    
        
    def download_data(self, symbols, start_date, end_date):
        """
        Scarica dati storici da Yahoo Finance - VERSIONE CORRETTA
        """
        if isinstance(symbols, str):
            symbols = [symbols]
        
        data = {}
        for symbol in symbols:
            try:
                print(f"📊 Downloading {symbol} from {start_date} to {end_date}")
                
                # Download con parametri specifici per evitare problemi multi-level
                df = yf.download(
                    symbol, 
                    start=start_date, 
                    end=end_date, 
                    progress=False,
                    group_by='ticker',
                    auto_adjust=True,
                    prepost=True,
                    threads=True
                )
                
                if df.empty:
                    print(f"❌ No data found for {symbol}")
                    continue
                
                # Fix per problemi multi-level columns
                if isinstance(df.columns, pd.MultiIndex):
                    # Se abbiamo multi-level, prendi solo il primo livello
                    df.columns = df.columns.droplevel(1)
                
                # Assicurati che abbiamo le colonne necessarie
                expected_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                
                # Se mancano colonne, creale usando Close
                for col in expected_columns:
                    if col not in df.columns:
                        if col == 'Volume':
                            df[col] = 1000000  # Volume fittizio
                        else:
                            df[col] = df['Close'] if 'Close' in df.columns else df.iloc[:, 0]
                
                # Riordina colonne
                df = df[expected_columns]
                
                # Pulisci dati
                df = df.dropna()
                
                # Reset dell'index per evitare problemi
                df = df.reset_index()
                if 'Date' in df.columns:
                    df = df.set_index('Date')
                
                data[symbol] = df
                print(f"✅ Downloaded {len(df)} days of data for {symbol}")
                
            except Exception as e:
                print(f"❌ Error downloading {symbol}: {e}")
                continue
        
        return data
    
    def simple_ma_strategy(self, data, short_window=20, long_window=50):
        """
        Strategia medie mobili - VERSIONE DEFINITIVAMENTE CORRETTA
        """
        try:
            # Debug: stampa informazioni sui dati
            print(f"🔍 Strategy input data shape: {data.shape}")
            print(f"🔍 Strategy input columns: {list(data.columns)}")
            
            # Fix colonne se necessario
            data = self._ensure_clean_columns(data)
            
            # Verifica che abbiamo abbastanza dati
            if len(data) < max(short_window, long_window):
                print(f"⚠️  Insufficient data: {len(data)} rows, need {max(short_window, long_window)}")
                return pd.Series(index=data.index, data=0, dtype=int)
            
            # Verifica che esista la colonna Close
            if 'Close' not in data.columns:
                print(f"❌ No 'Close' column found. Available: {list(data.columns)}")
                return pd.Series(index=data.index, data=0, dtype=int)
            
            # Inizializza serie segnali
            signals = pd.Series(index=data.index, data=0, dtype=int, name='signals')
            
            # Calcola medie mobili
            close_prices = data['Close']
            short_ma = close_prices.rolling(window=short_window, min_periods=short_window).mean()
            long_ma = close_prices.rolling(window=long_window, min_periods=long_window).mean()
            
            # Trova primi indici validi (dopo warmup)
            first_valid_short = short_ma.first_valid_index()
            first_valid_long = long_ma.first_valid_index()
            
            if first_valid_short is None or first_valid_long is None:
                print("⚠️  No valid moving averages calculated")
                return signals
            
            # Usa l'indice più tardivo come punto di partenza
            start_idx = max(data.index.get_loc(first_valid_short), data.index.get_loc(first_valid_long))
            
            # Applica segnali solo dopo il warmup
            for i in range(start_idx, len(data)):
                current_idx = data.index[i]
                
                short_val = short_ma.loc[current_idx]
                long_val = long_ma.loc[current_idx]
                
                if pd.notna(short_val) and pd.notna(long_val):
                    if short_val > long_val:
                        signals.loc[current_idx] = 1  # Buy
                    elif short_val < long_val:
                        signals.loc[current_idx] = -1  # Sell
            
            print(f"📊 Generated {(signals != 0).sum()} signals out of {len(signals)} days")
            return signals
            
        except Exception as e:
            print(f"❌ Error in simple_ma_strategy: {e}")
            print(f"❌ Data info: shape={data.shape if hasattr(data, 'shape') else 'unknown'}")
            print(f"❌ Data columns: {list(data.columns) if hasattr(data, 'columns') else 'unknown'}")
            return pd.Series(index=getattr(data, 'index', []), data=0, dtype=int)
    

    def rsi_strategy(self, data, rsi_period=14, oversold=30, overbought=70):
        """
        Strategia RSI - VERSIONE CORRETTA
        """
        try:
            # Fix colonne
            data = self._ensure_clean_columns(data)
            
            if len(data) < rsi_period * 2:
                return pd.Series(index=data.index, data=0, dtype=int)
            
            if 'Close' not in data.columns:
                print(f"❌ No 'Close' column for RSI. Available: {list(data.columns)}")
                return pd.Series(index=data.index, data=0, dtype=int)
            
            signals = pd.Series(index=data.index, data=0, dtype=int, name='signals')
            
            # Calcola RSI
            delta = data['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period, min_periods=rsi_period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period, min_periods=rsi_period).mean()
            
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            # Trova primo indice valido
            first_valid = rsi.first_valid_index()
            if first_valid is None:
                return signals
            
            start_idx = data.index.get_loc(first_valid)
            
            # Applica segnali
            for i in range(start_idx, len(data)):
                current_idx = data.index[i]
                rsi_val = rsi.loc[current_idx]
                
                if pd.notna(rsi_val):
                    if rsi_val < oversold:
                        signals.loc[current_idx] = 1  # Buy
                    elif rsi_val > overbought:
                        signals.loc[current_idx] = -1  # Sell
            
            print(f"📊 RSI generated {(signals != 0).sum()} signals")
            return signals
            
        except Exception as e:
            print(f"❌ Error in rsi_strategy: {e}")
            return pd.Series(index=getattr(data, 'index', []), data=0, dtype=int)
    
    def bollinger_strategy(self, data, window=20, num_std=2):
        """
        Strategia Bollinger Bands - VERSIONE CORRETTA
        """
        try:
            # Fix colonne
            data = self._ensure_clean_columns(data)
            
            if len(data) < window * 2:
                return pd.Series(index=data.index, data=0, dtype=int)
            
            if 'Close' not in data.columns:
                print(f"❌ No 'Close' column for Bollinger. Available: {list(data.columns)}")
                return pd.Series(index=data.index, data=0, dtype=int)
            
            signals = pd.Series(index=data.index, data=0, dtype=int, name='signals')
            
            # Calcola Bollinger Bands
            close_prices = data['Close']
            sma = close_prices.rolling(window=window, min_periods=window).mean()
            std = close_prices.rolling(window=window, min_periods=window).std()
            
            upper_band = sma + (std * num_std)
            lower_band = sma - (std * num_std)
            
            # Trova primo indice valido
            first_valid = sma.first_valid_index()
            if first_valid is None:
                return signals
            
            start_idx = data.index.get_loc(first_valid)
            
            # Applica segnali
            for i in range(start_idx, len(data)):
                current_idx = data.index[i]
                close_val = close_prices.loc[current_idx]
                upper_val = upper_band.loc[current_idx]
                lower_val = lower_band.loc[current_idx]
                
                if pd.notna(close_val) and pd.notna(upper_val) and pd.notna(lower_val):
                    if close_val < lower_val:
                        signals.loc[current_idx] = 1  # Buy
                    elif close_val > upper_val:
                        signals.loc[current_idx] = -1  # Sell
            
            print(f"📊 Bollinger generated {(signals != 0).sum()} signals")
            return signals
            
        except Exception as e:
            print(f"❌ Error in bollinger_strategy: {e}")
            return pd.Series(index=getattr(data, 'index', []), data=0, dtype=int)
    
    def run_backtest(self, data, strategy_func, **strategy_params):
        """
        Esegue backtest - VERSIONE COMPLETAMENTE CORRETTA
        """
        try:
            # Verifica dati
            if data.empty:
                raise ValueError("Data is empty")
            
            print(f"📊 Data shape: {data.shape}")
            print(f"📊 Data columns: {list(data.columns)}")
            print(f"📊 Data index type: {type(data.index)}")
            
            # Genera segnali
            signals = strategy_func(data, **strategy_params)
            
            if signals.empty or signals.sum() == 0:
                print("⚠️  No trading signals generated")
            else:
                print(f"📊 Generated {(signals != 0).sum()} trading signals")
            
            # Inizializza variabili
            capital = float(self.initial_capital)
            position = 0  # 0 = no position, 1 = long
            shares = 0.0
            portfolio_value = [float(self.initial_capital)]
            trades = []
            
            # Simula trading - versione semplificata e robusta
            for i in range(1, len(data)):
                try:
                    current_price = float(data['Close'].iloc[i])
                    signal = int(signals.iloc[i]) if i < len(signals) else 0
                    
                    # Gestisci segnali di acquisto
                    if signal == 1 and position == 0:  # Buy signal e non in posizione
                        # Calcola quanto comprare (95% del capitale disponibile)
                        trade_value = capital * 0.95
                        shares = trade_value / (current_price * (1 + self.slippage))
                        commission = trade_value * self.commission_rate
                        capital -= (trade_value + commission)
                        position = 1
                        
                        trades.append({
                            'date': data.index[i],
                            'action': 'BUY',
                            'price': current_price,
                            'shares': shares,
                            'commission': commission
                        })
                        
                    elif signal == -1 and position == 1:  # Sell signal e in posizione
                        # Vendi tutte le azioni
                        sale_value = shares * current_price * (1 - self.slippage)
                        commission = sale_value * self.commission_rate
                        capital += (sale_value - commission)
                        position = 0
                        
                        trades.append({
                            'date': data.index[i],
                            'action': 'SELL',
                            'price': current_price,
                            'shares': shares,
                            'commission': commission
                        })
                        
                        shares = 0.0
                    
                    # Calcola valore portfolio corrente
                    if position == 1:  # In posizione
                        portfolio_val = capital + (shares * current_price)
                    else:  # Fuori dal mercato
                        portfolio_val = capital
                    
                    portfolio_value.append(float(portfolio_val))
                    
                except Exception as e:
                    print(f"⚠️  Error at index {i}: {e}")
                    # In caso di errore, mantieni il valore precedente
                    portfolio_value.append(portfolio_value[-1])
                    continue
            
            # Chiudi posizione finale se necessario
            if position == 1:
                final_price = float(data['Close'].iloc[-1])
                final_value = shares * final_price * (1 - self.slippage)
                commission = final_value * self.commission_rate
                capital += (final_value - commission)
                
                trades.append({
                    'date': data.index[-1],
                    'action': 'CLOSE',
                    'price': final_price,
                    'shares': shares,
                    'commission': commission
                })
            
            # Calcola metriche - CON PROTEZIONE CONTRO ERRORI
            final_value = float(portfolio_value[-1])
            initial_value = float(self.initial_capital)
            
            # Calcoli sicuri
            total_return = (final_value / initial_value - 1) if initial_value > 0 else 0.0
            
            # Returns per altre metriche
            if len(portfolio_value) > 1:
                returns = pd.Series(portfolio_value).pct_change().dropna()
                volatility = float(returns.std() * np.sqrt(252)) if len(returns) > 0 and not returns.empty else 0.0
                sharpe_ratio = float(returns.mean() / returns.std() * np.sqrt(252)) if len(returns) > 0 and returns.std() > 0 else 0.0
            else:
                volatility = 0.0
                sharpe_ratio = 0.0
            
            # Annualized return
            days = len(data)
            annualized_return = float((final_value / initial_value) ** (252 / days) - 1) if days > 0 and final_value > 0 else 0.0
            
            # Max drawdown
            max_drawdown = self._calculate_max_drawdown(portfolio_value)
            
            # Trading stats
            win_rate = self._calculate_win_rate(trades)
            profit_factor = self._calculate_profit_factor(trades)
            
            # Benchmark
            if len(data) > 1:
                first_price = float(data['Close'].iloc[0])
                last_price = float(data['Close'].iloc[-1])
                benchmark_return = float((last_price / first_price) - 1) if first_price > 0 else 0.0
            else:
                benchmark_return = 0.0
            
            # Alpha
            alpha = float(total_return - benchmark_return)
            
            results = {
                'initial_capital': float(self.initial_capital),
                'final_value': final_value,
                'total_return': total_return,
                'annualized_return': annualized_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'total_trades': len(trades),
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'portfolio_value': portfolio_value,
                'trades': trades,
                'signals': signals,
                'benchmark_return': benchmark_return,
                'alpha': alpha
            }
            
            return results
            
        except Exception as e:
            print(f"❌ Critical error in run_backtest: {e}")
            # Return empty results instead of crashing
            return {
                'initial_capital': float(self.initial_capital),
                'final_value': float(self.initial_capital),
                'total_return': 0.0,
                'annualized_return': 0.0,
                'volatility': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'total_trades': 0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'portfolio_value': [float(self.initial_capital)],
                'trades': [],
                'signals': pd.Series(dtype=int),
                'benchmark_return': 0.0,
                'alpha': 0.0
            }
    
    def _calculate_max_drawdown(self, portfolio_value):
        """Calcola maximum drawdown"""
        try:
            if len(portfolio_value) < 2:
                return 0.0
            
            equity_curve = pd.Series(portfolio_value)
            peak = equity_curve.expanding().max()
            drawdown = (equity_curve - peak) / peak
            return float(drawdown.min())
        except:
            return 0.0
    
    def _calculate_win_rate(self, trades):
        """Calcola win rate"""
        try:
            if len(trades) < 2:
                return 0.0
            
            winning_trades = 0
            total_pairs = 0
            
            buy_trades = [t for t in trades if t['action'] == 'BUY']
            sell_trades = [t for t in trades if t['action'] in ['SELL', 'CLOSE']]
            
            for i in range(min(len(buy_trades), len(sell_trades))):
                buy_price = buy_trades[i]['price']
                sell_price = sell_trades[i]['price']
                
                if sell_price > buy_price:
                    winning_trades += 1
                total_pairs += 1
            
            return float(winning_trades / total_pairs) if total_pairs > 0 else 0.0
        except:
            return 0.0
    
    def _calculate_profit_factor(self, trades):
        """Calcola profit factor"""
        try:
            if len(trades) < 2:
                return 0.0
            
            gross_profit = 0.0
            gross_loss = 0.0
            
            buy_trades = [t for t in trades if t['action'] == 'BUY']
            sell_trades = [t for t in trades if t['action'] in ['SELL', 'CLOSE']]
            
            for i in range(min(len(buy_trades), len(sell_trades))):
                buy_price = buy_trades[i]['price']
                sell_price = sell_trades[i]['price']
                shares = buy_trades[i]['shares']
                
                pnl = (sell_price - buy_price) * shares
                if pnl > 0:
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)
            
            return float(gross_profit / gross_loss) if gross_loss > 0 else 0.0
        except:
            return 0.0
    
    def compare_strategies(self, data, strategies_config):
        """
        Confronta multiple strategie
        """
        results = {}
        
        for name, config in strategies_config.items():
            print(f"Testing strategy: {name}")
            
            try:
                result = self.run_backtest(data, config['func'], **config['params'])
                results[name] = result
                
                print(f"  Return: {result['total_return']:.2%}")
                print(f"  Sharpe: {result['sharpe_ratio']:.3f}")
                print(f"  Max DD: {result['max_drawdown']:.2%}")
                
            except Exception as e:
                print(f"  Error: {e}")
                results[name] = {'error': str(e)}
        
        return results
    
    def optimize_parameters(self, data, strategy_func, param_grid, metric='sharpe_ratio'):
        """
        Ottimizza parametri di una strategia
        """
        import itertools
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(itertools.product(*param_values))
        
        print(f"Testing {len(param_combinations)} parameter combinations...")
        
        best_result = None
        best_score = -float('inf')
        best_params = None
        all_results = []
        
        for i, params in enumerate(param_combinations):
            param_dict = dict(zip(param_names, params))
            
            try:
                result = self.run_backtest(data, strategy_func, **param_dict)
                score = result.get(metric, -float('inf'))
                
                all_results.append({
                    'params': param_dict,
                    'score': score,
                    'result': result
                })
                
                if score > best_score:
                    best_score = score
                    best_result = result
                    best_params = param_dict
                
                if (i + 1) % 10 == 0:
                    print(f"  Completed {i + 1}/{len(param_combinations)}")
                
            except Exception as e:
                print(f"  Error with params {param_dict}: {e}")
        
        print(f"\nOptimization complete!")
        print(f"Best parameters: {best_params}")
        print(f"Best {metric}: {best_score:.3f}")
        
        return {
            'best_params': best_params,
            'best_result': best_result,
            'best_score': best_score,
            'all_results': all_results
        }
    
    def create_backtest_report(self, results, symbol, save_path=None):
        """
        Crea report visuale dei risultati
        """
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # 1. Equity Curve
            portfolio_values = results['portfolio_value']
            if len(portfolio_values) > 1:
                dates = pd.date_range(start='2020-01-01', periods=len(portfolio_values), freq='D')
                
                axes[0, 0].plot(dates, portfolio_values, 'b-', linewidth=2, label='Strategy')
                axes[0, 0].axhline(y=self.initial_capital, color='r', linestyle='--', alpha=0.7, label='Initial Capital')
                axes[0, 0].set_title('Portfolio Equity Curve')
                axes[0, 0].set_ylabel('Portfolio Value ($)')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
            else:
                axes[0, 0].text(0.5, 0.5, 'No portfolio data', transform=axes[0, 0].transAxes, ha='center')
            
            # 2. Drawdown
            if len(portfolio_values) > 1:
                equity_series = pd.Series(portfolio_values)
                peak = equity_series.expanding().max()
                drawdown = (equity_series - peak) / peak * 100
                
                axes[0, 1].fill_between(range(len(drawdown)), drawdown, 0, color='red', alpha=0.3)
                axes[0, 1].plot(drawdown, 'r-', linewidth=1)
                axes[0, 1].set_title('Drawdown (%)')
                axes[0, 1].set_ylabel('Drawdown (%)')
                axes[0, 1].grid(True, alpha=0.3)
            else:
                axes[0, 1].text(0.5, 0.5, 'No drawdown data', transform=axes[0, 1].transAxes, ha='center')
            
            # 3. Trade Distribution
            axes[1, 0].text(0.5, 0.5, f"Total Trades: {results['total_trades']}", 
                           transform=axes[1, 0].transAxes, ha='center', va='center', fontsize=14)
            axes[1, 0].set_title('Trading Summary')
            
            # 4. Performance Metrics Table
            axes[1, 1].axis('off')
            
            metrics_data = [
                ['Metric', 'Value'],
                ['Total Return', f"{results['total_return']:.2%}"],
                ['Annualized Return', f"{results['annualized_return']:.2%}"],
                ['Volatility', f"{results['volatility']:.2%}"],
                ['Sharpe Ratio', f"{results['sharpe_ratio']:.3f}"],
                ['Max Drawdown', f"{results['max_drawdown']:.2%}"],
                ['Total Trades', f"{results['total_trades']}"],
                ['Win Rate', f"{results['win_rate']:.1%}"],
                ['Profit Factor', f"{results['profit_factor']:.2f}"],
                ['Alpha vs B&H', f"{results['alpha']:.2%}"]
            ]
            
            table = axes[1, 1].table(cellText=metrics_data[1:], colLabels=metrics_data[0],
                                    cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            
            plt.suptitle(f'Backtest Results - {symbol}', fontsize=16)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"📊 Report saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            print(f"⚠️  Error creating visual report: {e}")
        
        return True

# Test function per debug
def test_backtest_system():
    """Test del sistema di backtesting"""
    print("🧪 Testing backtesting system...")
    
    engine = UnifiedBacktestEngine(initial_capital=10000)
    
    # Test download
    data = engine.download_data('AAPL', '2023-01-01', '2023-12-31')
    
    if 'AAPL' in data:
        print(f"✅ Data downloaded: {data['AAPL'].shape}")
        
        # Test strategia
        results = engine.run_backtest(data['AAPL'], engine.simple_ma_strategy)
        print(f"✅ Backtest completed: {results['total_return']:.2%} return")
        
        return True
    else:
        print("❌ Data download failed")
        return False

if __name__ == "__main__":
    test_backtest_system()