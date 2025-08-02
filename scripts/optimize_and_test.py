"""
Script completo per testare e ottimizzare strategie
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from unified_backtesting import UnifiedBacktestEngine
from data.data_manager import DataManager
from config.trading_config import COMMISSION_MODELS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

def test_multiple_strategies(symbol='AAPL', start_date='2022-01-01', end_date='2024-01-01'):
    """
    Testa multiple strategie sullo stesso asset
    """
    print(f"🎯 TESTING MULTIPLE STRATEGIES ON {symbol}")
    print("=" * 60)
    
    # Setup
    data_manager = DataManager()
    engine = UnifiedBacktestEngine(initial_capital=10000, commission_rate=0.001)
    
    # Download data
    data = data_manager.download_data(symbol, start_date, end_date)
    if symbol not in data:
        print(f"❌ No data for {symbol}")
        return
    
    asset_data = data[symbol]
    
    # Definisci strategie da testare
    strategies = {
        'MA_Fast_10_30': {
            'func': engine.simple_ma_strategy,
            'params': {'short_window': 10, 'long_window': 30}
        },
        'MA_Medium_20_50': {
            'func': engine.simple_ma_strategy,
            'params': {'short_window': 20, 'long_window': 50}
        },
        'MA_Slow_50_100': {
            'func': engine.simple_ma_strategy,
            'params': {'short_window': 50, 'long_window': 100}
        },
        'RSI_Aggressive': {
            'func': engine.rsi_strategy,
            'params': {'rsi_period': 14, 'oversold': 20, 'overbought': 80}
        },
        'RSI_Conservative': {
            'func': engine.rsi_strategy,
            'params': {'rsi_period': 21, 'oversold': 30, 'overbought': 70}
        },
        'Bollinger_Tight': {
            'func': engine.bollinger_strategy,
            'params': {'window': 20, 'num_std': 1.5}
        },
        'Bollinger_Wide': {
            'func': engine.bollinger_strategy,
            'params': {'window': 20, 'num_std': 2.5}
        }
    }
    
    # Test tutte le strategie
    results = {}
    for name, config in strategies.items():
        print(f"\n📊 Testing {name}...")
        try:
            result = engine.run_backtest(asset_data, config['func'], **config['params'])
            results[name] = result
            
            print(f"   Return: {result['total_return']:8.2%}")
            print(f"   Sharpe: {result['sharpe_ratio']:8.3f}")
            print(f"   MaxDD:  {result['max_drawdown']:8.2%}")
            print(f"   Trades: {result['total_trades']:8d}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Analizza risultati
    print(f"\n🏆 STRATEGY RANKING:")
    print("-" * 60)
    
    # Ordina per Sharpe Ratio
    sorted_by_sharpe = sorted(results.items(), key=lambda x: x[1]['sharpe_ratio'], reverse=True)
    
    print(f"{'Strategy':<20} {'Return':<8} {'Sharpe':<8} {'MaxDD':<8} {'Trades':<8}")
    print("-" * 60)
    
    for name, result in sorted_by_sharpe:
        print(f"{name:<20} {result['total_return']:>7.2%} {result['sharpe_ratio']:>7.3f} "
              f"{result['max_drawdown']:>7.2%} {result['total_trades']:>7d}")
    
    # Trova migliore strategia
    best_strategy_name = sorted_by_sharpe[0][0]
    best_result = sorted_by_sharpe[0][1]
    
    print(f"\n🎯 BEST STRATEGY: {best_strategy_name}")
    print(f"   Return: {best_result['total_return']:.2%}")
    print(f"   Sharpe: {best_result['sharpe_ratio']:.3f}")
    print(f"   vs Buy&Hold: {best_result['alpha']:.2%}")
    
    return results, best_strategy_name

def optimize_ma_parameters(symbol='AAPL', start_date='2022-01-01', end_date='2024-01-01'):
    """
    Ottimizza parametri della strategia Moving Average
    """
    print(f"\n🔧 OPTIMIZING MA PARAMETERS FOR {symbol}")
    print("=" * 60)
    
    # Setup
    data_manager = DataManager()
    engine = UnifiedBacktestEngine(initial_capital=10000)
    
    # Download data
    data = data_manager.download_data(symbol, start_date, end_date)
    if symbol not in data:
        return None
    
    # Griglia parametri da testare
    short_windows = [5, 10, 15, 20, 25, 30]
    long_windows = [40, 50, 60, 80, 100, 120]
    
    print(f"Testing {len(short_windows) * len(long_windows)} parameter combinations...")
    
    best_result = None
    best_sharpe = -float('inf')
    best_params = None
    all_results = []
    
    for short_win in short_windows:
        for long_win in long_windows:
            if short_win >= long_win:  # Skip invalid combinations
                continue
            
            try:
                result = engine.run_backtest(
                    data[symbol], 
                    engine.simple_ma_strategy,
                    short_window=short_win,
                    long_window=long_win
                )
                
                all_results.append({
                    'short_window': short_win,
                    'long_window': long_win,
                    'total_return': result['total_return'],
                    'sharpe_ratio': result['sharpe_ratio'],
                    'max_drawdown': result['max_drawdown'],
                    'total_trades': result['total_trades']
                })
                
                if result['sharpe_ratio'] > best_sharpe:
                    best_sharpe = result['sharpe_ratio']
                    best_result = result
                    best_params = {'short_window': short_win, 'long_window': long_win}
                
            except Exception as e:
                print(f"Error with MA({short_win},{long_win}): {e}")
                continue
    
    # Mostra risultati
    results_df = pd.DataFrame(all_results)
    
    print(f"\n🏆 OPTIMIZATION RESULTS:")
    print(f"Best parameters: MA({best_params['short_window']}, {best_params['long_window']})")
    print(f"Best Sharpe: {best_sharpe:.3f}")
    print(f"Best Return: {best_result['total_return']:.2%}")
    
    # Top 5 combinazioni
    print(f"\n📊 TOP 5 COMBINATIONS:")
    top_5 = results_df.nlargest(5, 'sharpe_ratio')
    for idx, row in top_5.iterrows():
        print(f"   MA({row['short_window']:2.0f},{row['long_window']:3.0f}): "
              f"Return {row['total_return']:7.2%}, Sharpe {row['sharpe_ratio']:6.3f}")
    
    # Create heatmap
    create_optimization_heatmap(results_df, symbol)
    
    return best_params, best_result, results_df

def create_optimization_heatmap(results_df, symbol):
    """
    Crea heatmap dei risultati di ottimizzazione
    """
    try:
        # Crea pivot table per heatmap
        heatmap_data = results_df.pivot(
            index='long_window', 
            columns='short_window', 
            values='sharpe_ratio'
        )
        
        plt.figure(figsize=(12, 8))
        
        # Heatmap Sharpe Ratio
        plt.subplot(2, 2, 1)
        import seaborn as sns
        sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn', center=0)
        plt.title(f'{symbol} - Sharpe Ratio Heatmap')
        plt.xlabel('Short Window')
        plt.ylabel('Long Window')
        
        # Heatmap Total Return
        plt.subplot(2, 2, 2)
        return_heatmap = results_df.pivot(
            index='long_window', 
            columns='short_window', 
            values='total_return'
        )
        sns.heatmap(return_heatmap, annot=True, fmt='.1%', cmap='RdYlGn', center=0)
        plt.title(f'{symbol} - Total Return Heatmap')
        plt.xlabel('Short Window')
        plt.ylabel('Long Window')
        
        # Scatter plot Return vs Sharpe
        plt.subplot(2, 2, 3)
        plt.scatter(results_df['total_return'], results_df['sharpe_ratio'], alpha=0.6)
        plt.xlabel('Total Return')
        plt.ylabel('Sharpe Ratio')
        plt.title('Return vs Sharpe Ratio')
        plt.grid(True, alpha=0.3)
        
        # Trades distribution
        plt.subplot(2, 2, 4)
        plt.hist(results_df['total_trades'], bins=15, alpha=0.7, edgecolor='black')
        plt.xlabel('Number of Trades')
        plt.ylabel('Frequency')
        plt.title('Trading Frequency Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.suptitle(f'Parameter Optimization Results - {symbol}', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"⚠️  Could not create heatmap: {e}")

def test_multiple_assets(assets=['AAPL', 'GOOGL', 'MSFT', 'TSLA'], strategy='ma'):
    """
    Testa la stessa strategia su asset diversi
    """
    print(f"\n🌐 TESTING {strategy.upper()} STRATEGY ON MULTIPLE ASSETS")
    print("=" * 60)
    
    # Setup
    data_manager = DataManager()
    engine = UnifiedBacktestEngine(initial_capital=10000)
    
    results = {}
    
    for asset in assets:
        print(f"\n📊 Testing {asset}...")
        
        try:
            # Download data
            data = data_manager.download_data(asset, '2022-01-01', '2024-01-01')
            
            if asset not in data:
                print(f"   ❌ No data for {asset}")
                continue
            
            # Test strategia
            if strategy == 'ma':
                result = engine.run_backtest(
                    data[asset], 
                    engine.simple_ma_strategy,
                    short_window=20, long_window=50
                )
            elif strategy == 'rsi':
                result = engine.run_backtest(
                    data[asset], 
                    engine.rsi_strategy,
                    rsi_period=14, oversold=30, overbought=70
                )
            else:
                result = engine.run_backtest(
                    data[asset], 
                    engine.bollinger_strategy,
                    window=20, num_std=2
                )
            
            results[asset] = result
            
            print(f"   Return: {result['total_return']:8.2%}")
            print(f"   Sharpe: {result['sharpe_ratio']:8.3f}")
            print(f"   Alpha:  {result['alpha']:8.2%}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Ranking
    print(f"\n🏆 ASSET RANKING ({strategy.upper()} Strategy):")
    print("-" * 50)
    
    sorted_assets = sorted(results.items(), key=lambda x: x[1]['total_return'], reverse=True)
    
    print(f"{'Asset':<8} {'Return':<8} {'Sharpe':<8} {'Alpha':<8} {'Trades':<8}")
    print("-" * 50)
    
    for asset, result in sorted_assets:
        print(f"{asset:<8} {result['total_return']:>7.2%} {result['sharpe_ratio']:>7.3f} "
              f"{result['alpha']:>7.2%} {result['total_trades']:>7d}")
    
    return results

def test_different_periods(symbol='AAPL', strategy='ma'):
    """
    Testa la stessa strategia su periodi diversi
    """
    print(f"\n📅 TESTING {strategy.upper()} ON DIFFERENT PERIODS")
    print("=" * 60)
    
    # Definisci periodi
    periods = [
        ('2020-01-01', '2021-12-31', '2020-2021 (Bull)'),
        ('2021-01-01', '2022-12-31', '2021-2022 (Volatile)'),
        ('2022-01-01', '2023-12-31', '2022-2023 (Bear->Bull)'),
        ('2023-01-01', '2024-01-01', '2023-2024 (Recent)')
    ]
    
    # Setup
    data_manager = DataManager()
    engine = UnifiedBacktestEngine(initial_capital=10000)
    
    results = {}
    
    for start_date, end_date, label in periods:
        print(f"\n📊 Testing period: {label}")
        
        try:
            # Download data per periodo
            data = data_manager.download_data(symbol, start_date, end_date)
            
            if symbol not in data:
                print(f"   ❌ No data for {symbol} in {label}")
                continue
            
            # Test strategia
            if strategy == 'ma':
                result = engine.run_backtest(
                    data[symbol], 
                    engine.simple_ma_strategy,
                    short_window=20, long_window=50
                )
            elif strategy == 'rsi':
                result = engine.run_backtest(
                    data[symbol], 
                    engine.rsi_strategy
                )
            else:
                result = engine.run_backtest(
                    data[symbol], 
                    engine.bollinger_strategy
                )
            
            results[label] = result
            
            print(f"   Return: {result['total_return']:8.2%}")
            print(f"   Sharpe: {result['sharpe_ratio']:8.3f}")
            print(f"   vs B&H: {result['alpha']:8.2%}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Summary
    print(f"\n📊 PERIOD PERFORMANCE SUMMARY:")
    print("-" * 60)
    
    for period, result in results.items():
        market_type = "✅" if result['alpha'] > 0 else "❌"
        print(f"{market_type} {period:<20}: Return {result['total_return']:>7.2%}, "
              f"Alpha {result['alpha']:>7.2%}")
    
    return results

def run_comprehensive_analysis(symbol='AAPL'):
    """
    Analisi completa: multiple strategie, ottimizzazione, e test
    """
    print(f"🎯 COMPREHENSIVE ANALYSIS FOR {symbol}")
    print("=" * 80)
    
    # 1. Test multiple strategie
    strategy_results, best_strategy = test_multiple_strategies(symbol)
    
    # 2. Ottimizza la migliore strategia
    if 'MA' in best_strategy:
        print(f"\n🔧 Optimizing best strategy: {best_strategy}")
        best_params, optimized_result, _ = optimize_ma_parameters(symbol)
        
        print(f"\n✨ OPTIMIZED RESULTS:")
        print(f"   Original: {strategy_results[best_strategy]['total_return']:.2%}")
        print(f"   Optimized: {optimized_result['total_return']:.2%}")
        print(f"   Improvement: {optimized_result['total_return'] - strategy_results[best_strategy]['total_return']:.2%}")
    
    # 3. Test su asset multipli
    print(f"\n🌐 Testing optimized strategy on other assets...")
    multi_asset_results = test_multiple_assets(['AAPL', 'GOOGL', 'MSFT', 'TSLA'])
    
    # 4. Test su periodi diversi
    period_results = test_different_periods(symbol)
    
    # 5. Summary finale
    print(f"\n🎯 FINAL RECOMMENDATIONS:")
    print("=" * 50)
    
    best_return = max(strategy_results.values(), key=lambda x: x['total_return'])
    best_sharpe = max(strategy_results.values(), key=lambda x: x['sharpe_ratio'])
    
    print(f"✅ Best Return Strategy: {best_return['total_return']:.2%}")
    print(f"✅ Best Sharpe Strategy: {best_sharpe['sharpe_ratio']:.3f}")
    
    # Trova asset migliore
    if multi_asset_results:
        best_asset = max(multi_asset_results.items(), key=lambda x: x[1]['total_return'])
        print(f"✅ Best Asset: {best_asset[0]} ({best_asset[1]['total_return']:.2%})")
    
    return {
        'strategies': strategy_results,
        'optimization': best_params if 'best_params' in locals() else None,
        'multi_asset': multi_asset_results,
        'periods': period_results
    }

def main():
    """
    Main function per script
    """
    parser = argparse.ArgumentParser(description='Strategy Optimization and Testing')
    parser.add_argument('--symbol', default='AAPL', help='Symbol to test')
    parser.add_argument('--mode', choices=['strategies', 'optimize', 'assets', 'periods', 'comprehensive'], 
                       default='comprehensive', help='Test mode')
    parser.add_argument('--strategy', choices=['ma', 'rsi', 'bollinger'], default='ma', help='Strategy type')
    
    args = parser.parse_args()
    
    if args.mode == 'strategies':
        test_multiple_strategies(args.symbol)
    elif args.mode == 'optimize':
        optimize_ma_parameters(args.symbol)
    elif args.mode == 'assets':
        test_multiple_assets(['AAPL', 'GOOGL', 'MSFT', 'TSLA'], args.strategy)
    elif args.mode == 'periods':
        test_different_periods(args.symbol, args.strategy)
    else:
        run_comprehensive_analysis(args.symbol)

if __name__ == "__main__":
    main()