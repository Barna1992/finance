import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import warnings
import itertools
import seaborn as sns
from matplotlib.patches import Rectangle
warnings.filterwarnings('ignore')

# [Mantieni tutte le classi originali: CommissionModel, BacktestEngine, TradingStrategy, 
#  MovingAverageCrossover, RSIStrategy, BollingerBandsStrategy, BacktestAnalyzer]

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


# NUOVA CLASSE PER L'ANALISI MULTI-PARAMETRO
class MultiParameterAnalyzer:
    """
    Classe per testare diverse combinazioni di parametri e periodi temporali
    """
    
    def __init__(self, engine_config=None):
        self.engine_config = engine_config or {
            'initial_capital': 10000,
            'commission_model': {'type': 'simple', 'rate': 0.001},
            'slippage': 0.0001
        }
    
    def run_parameter_sweep(self, symbol, short_windows, long_windows, date_ranges):
        """
        Esegue un sweep di parametri su diverse combinazioni di finestre e periodi
        
        Args:
            symbol: Simbolo da testare (es. "AAPL")
            short_windows: Lista di finestre brevi (es. [5, 10, 20])
            long_windows: Lista di finestre lunghe (es. [50, 100, 200])
            date_ranges: Lista di tuple (start_date, end_date, label)
        
        Returns:
            DataFrame con tutti i risultati
        """
        results = []
        total_combinations = len(short_windows) * len(long_windows) * len(date_ranges)
        current = 0
        
        print(f"Eseguendo {total_combinations} test...")
        
        for short_win in short_windows:
            for long_win in long_windows:
                if short_win >= long_win:  # Skip invalid combinations
                    continue
                    
                for start_date, end_date, period_label in date_ranges:
                    current += 1
                    print(f"Progresso: {current}/{total_combinations} - "
                          f"MA({short_win},{long_win}) {period_label}")
                    
                    try:
                        # Crea strategia con parametri specifici
                        strategy = MovingAverageCrossover(short_win, long_win)
                        
                        # Crea engine
                        engine = BacktestEngine(**self.engine_config)
                        
                        # Esegue backtest
                        result = engine.run_backtest(strategy, symbol, start_date, end_date)
                        
                        if result:
                            # Aggiungi informazioni sui parametri
                            result.update({
                                'short_window': short_win,
                                'long_window': long_win,
                                'period_label': period_label,
                                'parameter_combo': f"MA({short_win},{long_win})"
                            })
                            results.append(result)
                            
                    except Exception as e:
                        print(f"Errore per MA({short_win},{long_win}) {period_label}: {e}")
        
        return pd.DataFrame(results)
    
    def create_heatmap_visualization(self, results_df, metric='total_return'):
        """
        Crea una heatmap per visualizzare i risultati per periodo
        """
        periods = results_df['period_label'].unique()
        n_periods = len(periods)
        
        fig, axes = plt.subplots(1, n_periods, figsize=(6*n_periods, 8))
        if n_periods == 1:
            axes = [axes]
        
        for i, period in enumerate(periods):
            period_data = results_df[results_df['period_label'] == period]
            
            # Crea pivot table per heatmap
            heatmap_data = period_data.pivot(
                index='long_window', 
                columns='short_window', 
                values=metric
            )
            
            # Crea heatmap
            sns.heatmap(
                heatmap_data, 
                annot=True, 
                fmt='.2%' if 'return' in metric else '.3f',
                cmap='RdYlGn',
                center=0 if 'return' in metric else None,
                ax=axes[i],
                cbar_kws={'label': metric.replace('_', ' ').title()}
            )
            
            axes[i].set_title(f'{metric.replace("_", " ").title()}\n{period}')
            axes[i].set_xlabel('Short Window')
            axes[i].set_ylabel('Long Window')
        
        plt.tight_layout()
        return fig
    
    def create_performance_comparison(self, results_df):
        """
        Crea grafici di confronto delle performance tra periodi
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Box plot dei rendimenti per periodo
        results_df.boxplot(column='total_return', by='period_label', ax=axes[0,0])
        axes[0,0].set_title('Distribuzione Rendimenti per Periodo')
        axes[0,0].set_xlabel('Periodo')
        axes[0,0].set_ylabel('Rendimento Totale')
        axes[0,0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        # 2. Scatter plot Rendimento vs Sharpe Ratio
        for period in results_df['period_label'].unique():
            period_data = results_df[results_df['period_label'] == period]
            axes[0,1].scatter(period_data['total_return'], period_data['sharpe_ratio'], 
                            label=period, alpha=0.7, s=50)
        
        axes[0,1].set_xlabel('Rendimento Totale')
        axes[0,1].set_ylabel('Sharpe Ratio')
        axes[0,1].set_title('Rendimento vs Sharpe Ratio')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        axes[0,1].xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        # 3. Bar plot delle migliori combinazioni
        top_performers = results_df.nlargest(10, 'total_return')
        y_pos = np.arange(len(top_performers))
        
        bars = axes[1,0].barh(y_pos, top_performers['total_return'])
        axes[1,0].set_yticks(y_pos)
        axes[1,0].set_yticklabels([f"{row['parameter_combo']}\n{row['period_label']}" 
                                  for _, row in top_performers.iterrows()])
        axes[1,0].set_xlabel('Rendimento Totale')
        axes[1,0].set_title('Top 10 Combinazioni')
        axes[1,0].xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        # Colora le barre in base al periodo
        colors = plt.cm.Set3(np.linspace(0, 1, len(results_df['period_label'].unique())))
        period_colors = dict(zip(results_df['period_label'].unique(), colors))
        
        for bar, (_, row) in zip(bars, top_performers.iterrows()):
            bar.set_color(period_colors[row['period_label']])
        
        # 4. Heatmap correlazioni tra metriche
        metrics = ['total_return', 'sharpe_ratio', 'max_drawdown', 'volatility', 'win_rate']
        corr_matrix = results_df[metrics].corr()
        
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   ax=axes[1,1], square=True)
        axes[1,1].set_title('Correlazione tra Metriche')
        
        plt.tight_layout()
        return fig
    
    def create_parameter_sensitivity_analysis(self, results_df):
        """
        Analizza la sensibilità ai parametri
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Rendimento medio per finestra breve
        short_window_performance = results_df.groupby('short_window')['total_return'].agg(['mean', 'std'])
        
        axes[0,0].errorbar(short_window_performance.index, 
                          short_window_performance['mean'],
                          yerr=short_window_performance['std'],
                          marker='o', capsize=5, capthick=2)
        axes[0,0].set_xlabel('Short Window')
        axes[0,0].set_ylabel('Rendimento Medio')
        axes[0,0].set_title('Sensibilità alla Finestra Breve')
        axes[0,0].grid(True, alpha=0.3)
        axes[0,0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        # 2. Rendimento medio per finestra lunga
        long_window_performance = results_df.groupby('long_window')['total_return'].agg(['mean', 'std'])
        
        axes[0,1].errorbar(long_window_performance.index, 
                          long_window_performance['mean'],
                          yerr=long_window_performance['std'],
                          marker='s', capsize=5, capthick=2, color='orange')
        axes[0,1].set_xlabel('Long Window')
        axes[0,1].set_ylabel('Rendimento Medio')
        axes[0,1].set_title('Sensibilità alla Finestra Lunga')
        axes[0,1].grid(True, alpha=0.3)
        axes[0,1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        # 3. Distribuzione del numero di trade
        results_df['num_trades'] = results_df['trades'].apply(len)
        
        for period in results_df['period_label'].unique():
            period_data = results_df[results_df['period_label'] == period]
            axes[1,0].hist(period_data['num_trades'], alpha=0.7, label=period, bins=20)
        
        axes[1,0].set_xlabel('Numero di Trades')
        axes[1,0].set_ylabel('Frequenza')
        axes[1,0].set_title('Distribuzione Numero di Trades')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. Rendimento vs Numero di trades
        for period in results_df['period_label'].unique():
            period_data = results_df[results_df['period_label'] == period]
            axes[1,1].scatter(period_data['num_trades'], period_data['total_return'], 
                            alpha=0.7, label=period, s=30)
        
        axes[1,1].set_xlabel('Numero di Trades')
        axes[1,1].set_ylabel('Rendimento Totale')
        axes[1,1].set_title('Rendimento vs Frequenza Trading')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        axes[1,1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        plt.tight_layout()
        return fig
    
    def generate_summary_report(self, results_df):
        """
        Genera un report riassuntivo dei risultati
        """
        print("\n" + "="*80)
        print("REPORT RIASSUNTIVO ANALISI MULTI-PARAMETRO")
        print("="*80)
        
        # Statistiche generali
        print(f"\nTotale combinazioni testate: {len(results_df)}")
        print(f"Simbolo analizzato: {results_df['symbol'].iloc[0]}")
        print(f"Periodi testati: {', '.join(results_df['period_label'].unique())}")
        
        # Migliori performance per periodo
        print(f"\n{'MIGLIORI PERFORMANCE PER PERIODO':^80}")
        print("-" * 80)
        
        for period in results_df['period_label'].unique():
            period_data = results_df[results_df['period_label'] == period]
            best = period_data.loc[period_data['total_return'].idxmax()]
            
            print(f"\n{period}:")
            print(f"  Migliore combinazione: MA({best['short_window']}, {best['long_window']})")
            print(f"  Rendimento: {best['total_return']:.2%}")
            print(f"  Sharpe Ratio: {best['sharpe_ratio']:.3f}")
            print(f"  Max Drawdown: {best['max_drawdown']:.2%}")
            print(f"  Numero trades: {len(best['trades'])}")
        
        # Analisi robustezza
        print(f"\n{'ANALISI ROBUSTEZZA':^80}")
        print("-" * 80)
        
        # Combinazioni che performano bene in tutti i periodi
        param_performance = results_df.groupby(['short_window', 'long_window'])['total_return'].agg(['mean', 'std', 'min'])
        robust_params = param_performance[
            (param_performance['mean'] > param_performance['mean'].quantile(0.75)) & 
            (param_performance['std'] < param_performance['std'].quantile(0.5))
        ].sort_values('mean', ascending=False)
        
        print(f"\nCombinazioni più robuste (alta media, bassa volatilità):")
        for (short, long), stats in robust_params.head(5).iterrows():
            print(f"  MA({short}, {long}): Rendimento medio {stats['mean']:.2%} "
                  f"(±{stats['std']:.2%}), Min: {stats['min']:.2%}")
        
        # Correlazioni interessanti
        print(f"\n{'CORRELAZIONI CHIAVE':^80}")
        print("-" * 80)
        
        metrics = ['total_return', 'sharpe_ratio', 'max_drawdown', 'volatility']
        correlations = results_df[metrics].corr()['total_return'].sort_values(key=abs, ascending=False)
        
        for metric, corr in correlations.items():
            if metric != 'total_return':
                print(f"  {metric.replace('_', ' ').title()} vs Rendimento: {corr:.3f}")
        
        return results_df


# Funzione principale per eseguire l'analisi
def run_comprehensive_analysis():
    """
    Esegue un'analisi completa con diversi parametri e periodi
    """
    
    # Configurazione
    symbol = "AAPL"
    
    # Definisci le finestre da testare
    short_windows = [5, 10, 15, 20, 25, 30]
    long_windows = [50, 100, 150, 200]
    
    # Definisci i periodi da testare
    date_ranges = [
        ("2010-01-01", "2015-12-31", "2010-2015"),
        ("2011-01-01", "2016-12-31", "2011-2016"),
        ("2012-01-01", "2017-12-31", "2012-2017"),
        ("2013-01-01", "2018-12-31", "2013-2018"),
        ("2014-01-01", "2019-12-31", "2014-2019"),
        ("2015-01-01", "2020-12-31", "2015-2020"), 
        ("2020-01-01", "2024-12-31", "2020-2024"),
    ]
    
    # Configura l'analyzer
    analyzer = MultiParameterAnalyzer({
        'initial_capital': 10000,
        'commission_model': CommissionModel.degiro(),  # Usa commissioni realistiche
        'slippage': 0.0001
    })
    
    # Esegui l'analisi
    print("Avvio analisi multi-parametro...")
    results_df = analyzer.run_parameter_sweep(symbol, short_windows, long_windows, date_ranges)
    
    if len(results_df) == 0:
        print("Nessun risultato ottenuto. Controlla i parametri.")
        return None
    
    # Genera visualizzazioni
    print("\nCreando visualizzazioni...")
    
    # 1. Heatmaps per ogni periodo
    fig1 = analyzer.create_heatmap_visualization(results_df, 'total_return')
    fig1.suptitle(f'Heatmap Rendimenti - {symbol}', fontsize=16, y=1.02)
    plt.show()
    
    # 2. Confronto performance
    fig2 = analyzer.create_performance_comparison(results_df)
    fig2.suptitle(f'Analisi Comparativa Performance - {symbol}', fontsize=16, y=1.02)
    plt.show()
    
    # 3. Analisi sensibilità parametri
    fig3 = analyzer.create_parameter_sensitivity_analysis(results_df)
    fig3.suptitle(f'Analisi Sensibilità Parametri - {symbol}', fontsize=16, y=1.02)
    plt.show()
    
    # 4. Genera report
    analyzer.generate_summary_report(results_df)
    
    return results_df


# Esempio di utilizzo
if __name__ == "__main__":
    # Esegui l'analisi completa
    results = run_comprehensive_analysis()
    
    # Opzionale: salva i risultati
    if results is not None:
        # Prepara dati per il salvataggio (rimuovi oggetti non serializzabili)
        results_clean = results.drop(['trades', 'portfolio_value', 'data'], axis=1)
        results_clean.to_csv(f"backtest_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", index=False)
        print(f"\nRisultati salvati in CSV con {len(results_clean)} record.")