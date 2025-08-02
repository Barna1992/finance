import pandas as pd
import numpy as np
from abc import ABC, abstractmethod

class BaseStrategy(ABC):
    """
    Classe base per tutte le strategie di trading
    """
    
    def __init__(self, name="Base Strategy"):
        self.name = name
        self.parameters = {}
    
    @abstractmethod
    def generate_signals(self, data):
        """
        Genera segnali di trading
        
        Args:
            data: DataFrame con dati OHLCV
            
        Returns:
            pd.Series con segnali: 1 (buy), -1 (sell), 0 (hold)
        """
        pass

class MomentumStrategy(BaseStrategy):
    """
    Strategia basata su momentum multi-timeframe
    """
    
    def __init__(self, short_period=10, medium_period=20, long_period=50):
        super().__init__("Momentum Strategy")
        self.short_period = short_period
        self.medium_period = medium_period
        self.long_period = long_period
    
    def generate_signals(self, data):
        """
        Genera segnali basati su momentum multi-timeframe
        """
        signals = pd.Series(index=data.index, data=0)
        
        # Calcola momentum per diversi periodi
        momentum_short = data['Close'].pct_change(self.short_period)
        momentum_medium = data['Close'].pct_change(self.medium_period) 
        momentum_long = data['Close'].pct_change(self.long_period)
        
        # Volume confirmation
        volume_ma = data['Volume'].rolling(20).mean()
        volume_spike = data['Volume'] > volume_ma * 1.5
        
        # Segnali buy: momentum positivo su tutti i timeframe + volume
        buy_condition = (
            (momentum_short > 0.02) & 
            (momentum_medium > 0.05) & 
            (momentum_long > 0.10) &
            volume_spike
        )
        
        # Segnali sell: momentum negativo + volume
        sell_condition = (
            (momentum_short < -0.02) & 
            (momentum_medium < -0.05) &
            volume_spike
        )
        
        signals[buy_condition] = 1
        signals[sell_condition] = -1
        
        return signals

class MeanReversionStrategy(BaseStrategy):
    """
    Strategia mean reversion con Bollinger Bands e RSI
    """
    
    def __init__(self, bb_period=20, bb_std=2, rsi_period=14):
        super().__init__("Mean Reversion Strategy") 
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
    
    def generate_signals(self, data):
        """
        Genera segnali mean reversion
        """
        signals = pd.Series(index=data.index, data=0)
        
        # Bollinger Bands
        rolling_mean = data['Close'].rolling(self.bb_period).mean()
        rolling_std = data['Close'].rolling(self.bb_period).std()
        
        upper_band = rolling_mean + (rolling_std * self.bb_std)
        lower_band = rolling_mean - (rolling_std * self.bb_std)
        
        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # Segnali buy: prezzo sotto banda inferiore + RSI oversold
        buy_condition = (data['Close'] < lower_band) & (rsi < 30)
        
        # Segnali sell: prezzo sopra banda superiore + RSI overbought  
        sell_condition = (data['Close'] > upper_band) & (rsi > 70)
        
        signals[buy_condition] = 1
        signals[sell_condition] = -1
        
        return signals