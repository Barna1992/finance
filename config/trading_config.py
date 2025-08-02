"""
Configurazioni principali per il sistema di trading
"""

# Parametri generali
INITIAL_CAPITAL = 10000
MAX_POSITIONS = 10
REBALANCE_FREQUENCY_DAYS = 21

# Parametri risk management
RISK_CONFIG = {
    'max_portfolio_risk': 0.15,
    'max_position_size': 0.20,
    'max_correlation': 0.70,
    'var_confidence': 0.05,
    'max_drawdown_limit': 0.15,
    'stop_loss_base': 0.03,
    'take_profit_base': 0.06
}

# Commissioni broker
COMMISSION_MODELS = {
    'degiro': {
        'type': 'fixed_plus_variable',
        'base_fee': 2.0,
        'variable_fee': 0.0003,
        'max_commission': 30.0,
        'min_commission': 2.0,
        'currency': 'EUR'
    },
    'interactive_brokers': {
        'type': 'tiered',
        'min_commission': 1.25,
        'tiers': [
            (300000, 0.0005),
            (3000000, 0.0003),
            (20000000, 0.0002),
            (float('inf'), 0.0001)
        ],
        'currency': 'EUR'
    },
    'simple': {
        'type': 'simple',
        'rate': 0.001
    }
}

# Asset universo
ASSET_UNIVERSE = {
    'stocks': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'NVDA', 'AMZN', 'META'],
    'etfs': ['SPY', 'QQQ', 'IWM', 'EFA', 'EEM'],
    'crypto': ['BTC-USD', 'ETH-USD'],
    'commodities': ['GLD', 'SLV', 'USO']
}

# Parametri strategie
STRATEGY_PARAMS = {
    'moving_average': {
        'short_windows': [10, 15, 20, 25],
        'long_windows': [40, 50, 60, 100]
    },
    'rsi': {
        'periods': [14, 21, 28],
        'oversold': [25, 30, 35],
        'overbought': [65, 70, 75]
    },
    'bollinger': {
        'windows': [15, 20, 25],
        'std_multipliers': [1.5, 2.0, 2.5]
    }
}