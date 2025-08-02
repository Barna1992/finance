"""
Script per eseguire backtesting
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from unified_backtesting import UnifiedBacktestEngine
from data.data_manager import DataManager
from config.trading_config import COMMISSION_MODELS
import argparse

def main():
    """Esegui backtest con parametri da command line"""
    parser = argparse.ArgumentParser(description='Run backtesting')
    parser.add_argument('--symbol', default='AAPL', help='Symbol to test')
    parser.add_argument('--strategy', default='ma', choices=['ma', 'rsi', 'bollinger'], 
                       help='Strategy to use')
    parser.add_argument('--start', default='2022-01-01', help='Start date')
    parser.add_argument('--end', default='2024-01-01', help='End date')
    parser.add_argument('--capital', type=float, default=10000, help='Initial capital')
    parser.add_argument('--broker', default='simple', choices=COMMISSION_MODELS.keys(),
                       help='Broker commission model')
    
    args = parser.parse_args()
    
    print(f"🚀 Running backtest for {args.symbol}")
    print(f"   Strategy: {args.strategy}")
    print(f"   Period: {args.start} to {args.end}")
    print(f"   Capital: ${args.capital:,.0f}")
    
    # Download data
    data_manager = DataManager()
    data = data_manager.download_data(args.symbol, args.start, args.end)
    
    if args.symbol not in data:
        print(f"❌ No data available for {args.symbol}")
        return
    
    # Setup backtest engine
    engine = UnifiedBacktestEngine(
        initial_capital=args.capital,
        commission_rate=COMMISSION_MODELS[args.broker].get('rate', 0.001)
    )
    
    # Select strategy
    strategy_map = {
        'ma': engine.simple_ma_strategy,
        'rsi': engine.rsi_strategy,
        'bollinger': engine.bollinger_strategy
    }
    
    strategy_func = strategy_map[args.strategy]
    
    # Run backtest
    print(f"\n📊 Running backtest...")
    results = engine.run_backtest(data[args.symbol], strategy_func)
    
    # Print results
    print(f"\n📈 BACKTEST RESULTS:")
    print(f"   Total Return: {results['total_return']:.2%}")
    print(f"   Annualized Return: {results['annualized_return']:.2%}")
    print(f"   Volatility: {results['volatility']:.2%}")
    print(f"   Sharpe Ratio: {results['sharpe_ratio']:.3f}")
    print(f"   Max Drawdown: {results['max_drawdown']:.2%}")
    print(f"   Total Trades: {results['total_trades']}")
    print(f"   Win Rate: {results['win_rate']:.1%}")
    print(f"   Alpha vs B&H: {results['alpha']:.2%}")
    
    # Create visual report
    try:
        engine.create_backtest_report(results, args.symbol)
        print(f"\n📊 Visual report created!")
    except Exception as e:
        print(f"⚠️  Could not create visual report: {e}")
    
    print(f"\n✅ Backtest completed!")

if __name__ == "__main__":
    main()