import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')

class CommissionModel:
    """
    Modelli di commissioni per diversi broker
    """
    
    @staticmethod
    def interactive_brokers_eu():
        """Commissioni Interactive Brokers Europa"""
        return {
            'type': 'tiered',
            'min_commission': 1.25,  # €1.25 minimo per trade
            'tiers': [
                (300000, 0.0005),    # 0.05% per i primi 300k
                (3000000, 0.0003),   # 0.03% da 300k a 3M
                (20000000, 0.0002),  # 0.02% da 3M a 20M
                (float('inf'), 0.0001) # 0.01% oltre 20M
            ],
            'max_commission': None,
            'currency': 'EUR'
        }
    
    @staticmethod
    def degiro():
        """Commissioni Degiro"""
        return {
            'type': 'fixed_plus_variable',
            'base_fee': 2.0,         # €2 fisso
            'variable_fee': 0.0003,  # 0.03% del valore
            'max_commission': 30.0,  # Max €30 per trade
            'min_commission': 2.0,   # Min €2 per trade
            'currency': 'EUR'
        }
    
    @staticmethod
    def etoro():
        """Commissioni eToro"""
        return {
            'type': 'spread_only',
            'spread': 0.0009,        # 0.09% spread medio
            'overnight_fee': 0.0001, # 0.01% per posizioni overnight
            'currency': 'USD'
        }
    
    @staticmethod
    def fineco():
        """Commissioni Fineco"""
        return {
            'type': 'tiered',
            'min_commission': 2.95,  # €2.95 minimo
            'tiers': [
                (1500, 0.0019),      # 0.19% fino a €1500
                (float('inf'), 0.0009) # 0.09% oltre €1500
            ],
            'max_commission': 19.0,  # Max €19 per trade
            'currency': 'EUR'
        }
    
    @staticmethod
    def calculate_commission(trade_value, commission_model):
        """
        Calcola la commissione per un trade specifico
        """
        if commission_model['type'] == 'tiered':
            commission = 0
            remaining_value = trade_value
            
            for tier_limit, rate in commission_model['tiers']:
                if remaining_value <= 0:
                    break
                    
                tier_value = min(remaining_value, tier_limit)
                commission += tier_value * rate
                remaining_value -= tier_value
            
            # Applica min/max
            if 'min_commission' in commission_model:
                commission = max(commission, commission_model['min_commission'])
            if 'max_commission' in commission_model and commission_model['max_commission']:
                commission = min(commission, commission_model['max_commission'])
                
        elif commission_model['type'] == 'fixed_plus_variable':
            commission = commission_model['base_fee'] + (trade_value * commission_model['variable_fee'])
            
            if 'min_commission' in commission_model:
                commission = max(commission, commission_model['min_commission'])
            if 'max_commission' in commission_model:
                commission = min(commission, commission_model['max_commission'])
                
        elif commission_model['type'] == 'spread_only':
            commission = trade_value * commission_model['spread']
            
        else:  # Percentuale semplice
            commission = trade_value * commission_model.get('rate', 0.001)
            
        return commission


class BacktestEngine:
    """
    Motore principale per il backtesting delle strategie di trading
    """
    
    def __init__(self, initial_capital=10000, commission_model=None, slippage=0.0001):
        self.initial_capital = initial_capital
        self.commission_model = commission_model or {'type': 'simple', 'rate': 0.001}
        self.slippage = slippage  # Slippage come percentuale
        self.results = {}
        
    def get_data(self, symbol, start_date, end_date):
        """
        Scarica i dati storici usando yfinance
        """
        try:
            data = yf.download(symbol, start=start_date, end=end_date)
            if data.empty:
                raise ValueError(f"Nessun dato trovato per {symbol}")
            
            # Fix for multi-level columns when downloading single symbol
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)
            
            return data
        except Exception as e:
            print(f"Errore nel download dei dati: {e}")
            return None
    
    def run_backtest(self, strategy, symbol, start_date, end_date):
        """
        Esegue il backtest di una strategia
        """
        # Scarica i dati
        data = self.get_data(symbol, start_date, end_date)
        if data is None:
            return None
            
        # Inizializza le variabili
        capital = self.initial_capital
        position = 0  # 0 = nessuna posizione, 1 = long, -1 = short
        shares = 0
        shares_price = 0
        trades = []
        portfolio_value = []
        
        # Genera i segnali della strategia
        signals = strategy.generate_signals(data)
        
        # Esegue il backtest
        for i in range(len(data)):
            current_price = data['Close'].iloc[i]
            current_date = data.index[i]
            signal = signals.iloc[i] if i < len(signals) else 0
            
            # Applica slippage al prezzo
            if signal != 0:
                if signal == 1:  # Buy - prezzo leggermente più alto
                    execution_price = current_price * (1 + self.slippage)
                else:  # Sell - prezzo leggermente più basso
                    execution_price = current_price * (1 - self.slippage)
            else:
                execution_price = current_price
            
            # Gestisce i segnali di trading
            if signal == 1 and position != 1:  # Segnale di acquisto
                if position == -1:  # Chiude posizione short (non implementata completamente)
                    position = 0
                
                # Apre posizione long
                position = 1
                trade_value = capital * 0.95  # Usa 95% del capitale disponibile
                commission = CommissionModel.calculate_commission(trade_value, self.commission_model)
                shares = (trade_value - commission) / execution_price
                shares_price = execution_price
                
                trades.append({
                    'date': current_date,
                    'action': 'BUY',
                    'price': execution_price,
                    'shares': shares,
                    'trade_value': trade_value,
                    'commission': commission,
                    'slippage': execution_price - current_price
                })
                
            elif signal == -1 and position == 1:  # Segnale di vendita
                # Chiude posizione long
                trade_value = shares * execution_price
                commission = CommissionModel.calculate_commission(trade_value, self.commission_model)
                capital = trade_value - commission
                
                # Reset position
                position = 0
                
                trades.append({
                    'date': current_date,
                    'action': 'SELL',
                    'price': execution_price,
                    'shares': shares,
                    'trade_value': trade_value,
                    'commission': commission,
                    'slippage': execution_price - current_price
                })
                
                shares = 0
                shares_price = 0
            
            # Calcola il valore del portfolio
            if position == 1 and shares > 0:
                portfolio_val = shares * current_price
            else:
                portfolio_val = capital
                
            portfolio_value.append(portfolio_val)
        
        # Calcola le metriche
        final_value = portfolio_value[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        # Calcola il benchmark (buy and hold)
        benchmark_return = (data['Close'].iloc[-1] - data['Close'].iloc[0]) / data['Close'].iloc[0]
        
        # Calcola commissioni totali
        total_commissions = sum(trade.get('commission', 0) for trade in trades)
        commission_impact = total_commissions / self.initial_capital
        
        results = {
            'symbol': symbol,
            'strategy': strategy.__class__.__name__,
            'start_date': start_date,
            'end_date': end_date,
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'benchmark_return': benchmark_return,
            'alpha': total_return - benchmark_return,
            'total_commissions': total_commissions,
            'commission_impact': commission_impact,
            'trades': trades,
            'portfolio_value': portfolio_value,
            'data': data
        }
        
        # Calcola metriche aggiuntive
        returns = pd.Series(portfolio_value).pct_change().dropna()
        results.update(self._calculate_metrics(returns, portfolio_value))
        
        return results
    
    def _calculate_metrics(self, returns, portfolio_value):
        """
        Calcola metriche aggiuntive per la performance
        """
        # Sharpe Ratio (assumendo risk-free rate = 0)
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else 0
        
        # Maximum Drawdown
        peak = pd.Series(portfolio_value).expanding().max()
        drawdown = (pd.Series(portfolio_value) - peak) / peak
        max_drawdown = drawdown.min()
        
        # Volatilità annualizzata
        volatility = returns.std() * np.sqrt(252)
        
        # Win Rate
        positive_returns = returns[returns > 0]
        win_rate = len(positive_returns) / len(returns) if len(returns) > 0 else 0
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'volatility': volatility,
            'win_rate': win_rate
        }


class TradingStrategy(ABC):
    """
    Classe base astratta per le strategie di trading
    """
    
    @abstractmethod
    def generate_signals(self, data):
        """
        Genera segnali di trading basati sui dati
        Deve restituire una Serie con valori: 1 (buy), -1 (sell), 0 (hold)
        """
        pass


class MovingAverageCrossover(TradingStrategy):
    """
    Strategia di crossover delle medie mobili
    """
    
    def __init__(self, short_window=20, long_window=50):
        self.short_window = short_window
        self.long_window = long_window
    
    def generate_signals(self, data):
        signals = pd.Series(index=data.index, data=0, dtype=int)
        
        # Calcola le medie mobili
        short_ma = data['Close'].rolling(window=self.short_window).mean()
        long_ma = data['Close'].rolling(window=self.long_window).mean()
        
        # Genera segnali usando .loc per evitare l'errore di indexing
        buy_condition = short_ma > long_ma
        sell_condition = short_ma < long_ma
        
        signals.loc[buy_condition] = 1   # Buy signal
        signals.loc[sell_condition] = -1  # Sell signal
        
        return signals


class RSIStrategy(TradingStrategy):
    """
    Strategia basata sull'RSI (Relative Strength Index)
    """
    
    def __init__(self, period=14, oversold=30, overbought=70):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def generate_signals(self, data):
        signals = pd.Series(index=data.index, data=0, dtype=int)
        
        # Calcola RSI
        rsi = self.calculate_rsi(data['Close'], self.period)
        
        # Genera segnali
        oversold_condition = rsi < self.oversold
        overbought_condition = rsi > self.overbought
        
        signals.loc[oversold_condition] = 1   # Buy signal (oversold)
        signals.loc[overbought_condition] = -1  # Sell signal (overbought)
        
        return signals
    
    def calculate_rsi(self, prices, period):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi


class BollingerBandsStrategy(TradingStrategy):
    """
    Strategia basata sulle Bande di Bollinger
    """
    
    def __init__(self, period=20, std_dev=2):
        self.period = period
        self.std_dev = std_dev
    
    def generate_signals(self, data):
        signals = pd.Series(index=data.index, data=0, dtype=int)
        
        # Calcola le Bande di Bollinger
        sma = data['Close'].rolling(window=self.period).mean()
        std = data['Close'].rolling(window=self.period).std()
        upper_band = sma + (std * self.std_dev)
        lower_band = sma - (std * self.std_dev)
        
        # Genera segnali
        buy_condition = data['Close'] < lower_band
        sell_condition = data['Close'] > upper_band
        
        signals.loc[buy_condition] = 1   # Buy signal (price below lower band)
        signals.loc[sell_condition] = -1  # Sell signal (price above upper band)
        
        return signals


class BacktestAnalyzer:
    """
    Classe per analizzare e visualizzare i risultati del backtest
    """
    
    @staticmethod
    def print_results(results):
        """
        Stampa i risultati del backtest
        """
        print(f"\n{'='*50}")
        print(f"RISULTATI BACKTEST - {results['strategy']}")
        print(f"{'='*50}")
        print(f"Simbolo: {results['symbol']}")
        print(f"Periodo: {results['start_date']} - {results['end_date']}")
        print(f"Capitale iniziale: €{results['initial_capital']:,.2f}")
        print(f"Valore finale: €{results['final_value']:,.2f}")
        print(f"Rendimento totale: {results['total_return']:.2%}")
        print(f"Rendimento benchmark: {results['benchmark_return']:.2%}")
        print(f"Alpha: {results['alpha']:.2%}")
        print(f"Commissioni totali: €{results['total_commissions']:,.2f}")
        print(f"Impatto commissioni: {results['commission_impact']:.2%}")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
        print(f"Max Drawdown: {results['max_drawdown']:.2%}")
        print(f"Volatilità: {results['volatility']:.2%}")
        print(f"Win Rate: {results['win_rate']:.2%}")
        print(f"Numero di trades: {len(results['trades'])}")
        
        # Analisi dettagliata dei trades
        if results['trades']:
            avg_commission = results['total_commissions'] / len(results['trades'])
            print(f"Commissione media per trade: €{avg_commission:.2f}")
            
            # Analizza lo slippage
            total_slippage = sum(abs(trade.get('slippage', 0)) for trade in results['trades'])
            avg_slippage = total_slippage / len(results['trades']) if results['trades'] else 0
            print(f"Slippage medio per trade: €{avg_slippage:.4f}")
    
    @staticmethod
    def plot_results(results):
        """
        Visualizza i risultati del backtest
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Grafico del prezzo e delle performance
        ax1.plot(results['data'].index, results['data']['Close'], label='Prezzo', alpha=0.7)
        ax1.set_title(f"Prezzo di {results['symbol']}")
        ax1.set_ylabel('Prezzo (€)')
        ax1.legend()
        ax1.grid(True)
        
        # Grafico del valore del portfolio
        portfolio_dates = results['data'].index[:len(results['portfolio_value'])]
        ax2.plot(portfolio_dates, results['portfolio_value'], 
                label=f"{results['strategy']}", color='green', linewidth=2)
        
        # Benchmark
        initial_shares = results['initial_capital'] / results['data']['Close'].iloc[0]
        benchmark_value = initial_shares * results['data']['Close']
        ax2.plot(results['data'].index, benchmark_value, 
                label='Buy & Hold', color='blue', alpha=0.7)
        
        ax2.set_title('Performance del Portfolio')
        ax2.set_ylabel('Valore (€)')
        ax2.set_xlabel('Data')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()


# Esempio di utilizzo con diversi modelli di commissioni
if __name__ == "__main__":
    
    # Test con diversi broker
    brokers_config = {
        'Interactive Brokers': {
            'commission_model': CommissionModel.interactive_brokers_eu(),
            'slippage': 0.0001  # 0.01% slippage
        },
        'Degiro': {
            'commission_model': CommissionModel.degiro(),
            'slippage': 0.0002  # 0.02% slippage
        },
        'Fineco': {
            'commission_model': CommissionModel.fineco(),
            'slippage': 0.0001
        },
        'eToro': {
            'commission_model': CommissionModel.etoro(),
            'slippage': 0.0009  # Principalmente spread
        }
    }
    
    # Strategia da testare
    strategy = MovingAverageCrossover(short_window=10, long_window=200)
    
    # Parametri del test
    symbol = "AAPL"
    start_date = "2004-01-01"
    end_date = "2024-12-31"
    initial_capital = 10000
    
    print("CONFRONTO COMMISSIONI TRA BROKER")
    print("="*60)
    
    all_results = []
    
    for broker_name, config in brokers_config.items():
        print(f"\nTestando con {broker_name}...")
        
        engine = BacktestEngine(
            initial_capital=initial_capital,
            commission_model=config['commission_model'],
            slippage=config['slippage']
        )
        
        results = engine.run_backtest(strategy, symbol, start_date, end_date)
        
        if results:
            results['broker'] = broker_name
            all_results.append(results)
            BacktestAnalyzer.print_results(results)
    
    # Confronto finale
    if all_results:
        print(f"\n{'='*80}")
        print("CONFRONTO FINALE TRA BROKER")
        print(f"{'='*80}")
        print(f"{'Broker':<20} {'Rendimento':<12} {'Commissioni':<12} {'Impatto':<8} {'Trades':<8}")
        print("-" * 80)
        
        for result in sorted(all_results, key=lambda x: x['total_return'], reverse=True):
            print(f"{result['broker']:<20} {result['total_return']:>10.2%} "
                  f"€{result['total_commissions']:>9.2f} {result['commission_impact']:>6.2%} "
                  f"{len(result['trades']):>6}")
        
        # Calcola il risparmio potenziale
        best_result = max(all_results, key=lambda x: x['total_return'])
        worst_result = min(all_results, key=lambda x: x['total_return'])
        
        saving = best_result['final_value'] - worst_result['final_value']
        print(f"\nRisparmio potenziale scegliendo il miglior broker: €{saving:.2f}")
        print(f"Differenza percentuale: {saving/initial_capital:.2%}")


class CommissionAnalyzer:
    """
    Classe per analizzare l'impatto delle commissioni
    """
    
    @staticmethod
    def simulate_commission_impact(strategy, symbol, start_date, end_date, 
                                 commission_rates=[0, 0.0005, 0.001, 0.002, 0.005]):
        """
        Simula l'impatto di diverse commissioni sulla stessa strategia
        """
        results = []
        
        for rate in commission_rates:
            commission_model = {'type': 'simple', 'rate': rate}
            engine = BacktestEngine(commission_model=commission_model)
            result = engine.run_backtest(strategy, symbol, start_date, end_date)
            
            if result:
                result['commission_rate'] = rate
                results.append(result)
        
        return results
    
    @staticmethod
    def plot_commission_impact(results):
        """
        Visualizza l'impatto delle commissioni sui rendimenti
        """
        import matplotlib.pyplot as plt
        
        rates = [r['commission_rate'] for r in results]
        returns = [r['total_return'] for r in results]
        
        plt.figure(figsize=(10, 6))
        plt.plot(rates, returns, 'o-', linewidth=2, markersize=8)
        plt.xlabel('Tasso di Commissione (%)')
        plt.ylabel('Rendimento Totale (%)')
        plt.title('Impatto delle Commissioni sui Rendimenti')
        plt.grid(True, alpha=0.3)
        
        # Formatta gli assi
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: '{:.2%}'.format(x)))
        
        plt.tight_layout()
        plt.show()
        
        # Stampa l'analisi
        print("\nANALISI IMPATTO COMMISSIONI:")
        print("-" * 40)
        for result in results:
            print(f"Commissione: {result['commission_rate']:.2%} - "
                  f"Rendimento: {result['total_return']:.2%}")


# Esempio di analisi delle commissioni
def analyze_commissions():
    strategy = MovingAverageCrossover(20, 50)
    results = CommissionAnalyzer.simulate_commission_impact(
        strategy, "AAPL", "2020-01-01", "2023-12-31"
    )
    
    if results:
        CommissionAnalyzer.plot_commission_impact(results)