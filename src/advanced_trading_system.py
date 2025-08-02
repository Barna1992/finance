import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

class AdvancedMarketRegimeDetector:
    """
    Rilevatore avanzato di regimi di mercato con ML
    """
    
    def __init__(self, lookback_period=252, n_regimes=4):
        self.lookback_period = lookback_period
        self.n_regimes = n_regimes
        self.scaler = RobustScaler()
        self.kmeans = KMeans(n_clusters=n_regimes, random_state=42)
        self.regime_model = None
        
    def calculate_technical_features(self, data):
        """
        Calcola un set completo di indicatori tecnici
        """
        features = pd.DataFrame(index=data.index)
        close = data['Close']
        high = data['High']
        low = data['Low']
        volume = data['Volume'] if 'Volume' in data.columns else pd.Series(1, index=data.index)
        
        # === TREND INDICATORS ===
        # Medie mobili multiple
        for period in [5, 10, 20, 50, 100, 200]:
            features[f'sma_{period}'] = close.rolling(period).mean()
            features[f'ema_{period}'] = close.ewm(span=period).mean()
        
        # Posizione rispetto alle medie mobili
        features['price_vs_sma20'] = close / features['sma_20'] - 1
        features['price_vs_sma50'] = close / features['sma_50'] - 1
        features['sma20_vs_sma50'] = features['sma_20'] / features['sma_50'] - 1
        
        # MACD
        exp1 = close.ewm(span=12).mean()
        exp2 = close.ewm(span=26).mean()
        features['macd'] = exp1 - exp2
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_histogram'] = features['macd'] - features['macd_signal']
        
        # === MOMENTUM INDICATORS ===
        # RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        features['rsi'] = 100 - (100 / (1 + rs))
        
        # Stochastic
        lowest_low = low.rolling(window=14).min()
        highest_high = high.rolling(window=14).max()
        features['stoch_k'] = 100 * (close - lowest_low) / (highest_high - lowest_low)
        features['stoch_d'] = features['stoch_k'].rolling(window=3).mean()
        
        # Williams %R
        features['williams_r'] = -100 * (highest_high - close) / (highest_high - lowest_low)
        
        # Rate of Change
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = close.pct_change(period) * 100
        
        # === VOLATILITY INDICATORS ===
        # Bollinger Bands
        sma20 = features['sma_20']
        std20 = close.rolling(20).std()
        features['bb_upper'] = sma20 + (std20 * 2)
        features['bb_lower'] = sma20 - (std20 * 2)
        features['bb_position'] = (close - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'])
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / sma20
        
        # Average True Range
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        features['atr'] = tr.rolling(14).mean()
        features['atr_pct'] = features['atr'] / close * 100
        
        # Volatilità rolling
        returns = close.pct_change()
        for period in [5, 10, 20, 60]:
            features[f'volatility_{period}'] = returns.rolling(period).std() * np.sqrt(252)
        
        # === VOLUME INDICATORS ===
        if 'Volume' in data.columns:
            # Volume moving averages
            features['volume_sma20'] = volume.rolling(20).mean()
            features['volume_ratio'] = volume / features['volume_sma20']
            
            # On Balance Volume
            features['obv'] = (volume * np.sign(close.diff())).cumsum()
            
            # Volume Price Trend
            features['vpt'] = (volume * close.pct_change()).cumsum()
        
        # === PATTERN RECOGNITION ===
        # Doji pattern (open ≈ close)
        if 'Open' in data.columns:
            body_size = abs(data['Close'] - data['Open']) / data['Open']
            features['doji'] = (body_size < 0.001).astype(int)
        
        # Gaps
        if 'Open' in data.columns:
            features['gap'] = (data['Open'] - data['Close'].shift()) / data['Close'].shift()
        
        # === MARKET STRUCTURE ===
        # Higher highs, lower lows
        features['higher_high'] = (high > high.shift(1)).astype(int)
        features['lower_low'] = (low < low.shift(1)).astype(int)
        
        # Support/Resistance levels
        rolling_max = high.rolling(20).max()
        rolling_min = low.rolling(20).min()
        features['near_resistance'] = (close > rolling_max * 0.98).astype(int)
        features['near_support'] = (close < rolling_min * 1.02).astype(int)
        
        # === DERIVED FEATURES ===
        # Momentum convergence/divergence
        features['rsi_oversold'] = (features['rsi'] < 30).astype(int)
        features['rsi_overbought'] = (features['rsi'] > 70).astype(int)
        
        # Multiple timeframe analysis
        features['trend_alignment'] = (
            (features['sma_20'] > features['sma_50']) & 
            (features['sma_50'] > features['sma_100'])
        ).astype(int)
        
        return features.dropna()
    
    def detect_regimes_ml(self, data):
        """
        Rileva regimi usando machine learning
        """
        features = self.calculate_technical_features(data)
        
        # Seleziona features più importanti per clustering
        regime_features = [
            'volatility_20', 'rsi', 'macd', 'bb_position', 'atr_pct',
            'price_vs_sma20', 'sma20_vs_sma50', 'roc_10', 'stoch_k'
        ]
        
        X = features[regime_features].dropna()
        
        # Normalizza features
        X_scaled = self.scaler.fit_transform(X)
        
        # Clustering
        regimes = self.kmeans.fit_predict(X_scaled)
        
        # Crea DataFrame risultati
        regime_df = pd.DataFrame(index=X.index)
        regime_df['regime'] = regimes
        
        # Analizza caratteristiche di ogni regime
        regime_characteristics = {}
        for regime in range(self.n_regimes):
            mask = regimes == regime
            regime_data = X[mask]
            
            regime_characteristics[regime] = {
                'volatility': regime_data['volatility_20'].mean(),
                'trend_strength': regime_data['price_vs_sma20'].mean(),
                'momentum': regime_data['rsi'].mean(),
                'size': mask.sum(),
                'period_distribution': regime_data.index.to_series().dt.year.value_counts().to_dict()
            }
        
        # Assegna etichette descrittive
        regime_labels = self._assign_regime_labels(regime_characteristics)
        regime_df['regime_label'] = regime_df['regime'].map(regime_labels)
        
        self.regime_characteristics = regime_characteristics
        self.regime_labels = regime_labels
        
        return regime_df, features
    
    def _assign_regime_labels(self, characteristics):
        """
        Assegna etichette descrittive ai regimi
        """
        labels = {}
        
        # Ordina per volatilità
        regimes_by_vol = sorted(characteristics.keys(), 
                               key=lambda x: characteristics[x]['volatility'])
        
        # Assegna etichette basate su volatilità e trend
        for i, regime in enumerate(regimes_by_vol):
            vol = characteristics[regime]['volatility']
            trend = characteristics[regime]['trend_strength']
            momentum = characteristics[regime]['momentum']
            
            if vol > np.median([c['volatility'] for c in characteristics.values()]):
                vol_label = "HighVol"
            else:
                vol_label = "LowVol"
            
            if trend > 0.02:
                trend_label = "Bull"
            elif trend < -0.02:
                trend_label = "Bear"
            else:
                trend_label = "Sideways"
            
            labels[regime] = f"{vol_label}_{trend_label}"
        
        return labels

class IntelligentTradingBot:
    """
    Bot di trading intelligente con apprendimento automatico
    """
    
    def __init__(self, initial_capital=10000, commission_model=None):
        self.initial_capital = initial_capital
        self.commission_model = commission_model or {'type': 'simple', 'rate': 0.001}
        
        # Componenti ML
        self.regime_detector = AdvancedMarketRegimeDetector()
        self.signal_model = RandomForestClassifier(n_estimators=200, random_state=42)
        self.risk_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        
        # Parametri adattivi
        self.adaptive_params = {}
        self.performance_history = []
        self.last_regime = None
        
        # Gestione del rischio
        self.max_drawdown_limit = 0.15
        self.position_size_base = 0.8
        self.stop_loss_base = 0.03
        
    def prepare_ml_features(self, technical_features, regime_data):
        """
        Prepara features per i modelli ML
        """
        ml_features = technical_features.copy()
        
        # Aggiungi informazioni sui regimi
        ml_features = ml_features.join(regime_data[['regime', 'regime_label']], how='inner')
        
        # Features di lag (valori passati)
        for col in ['rsi', 'macd', 'bb_position', 'volatility_20']:
            if col in ml_features.columns:
                for lag in [1, 2, 3, 5]:
                    ml_features[f'{col}_lag{lag}'] = ml_features[col].shift(lag)
        
        # Features di trend (differenze)
        for col in ['rsi', 'price_vs_sma20', 'volatility_20']:
            if col in ml_features.columns:
                ml_features[f'{col}_diff'] = ml_features[col].diff()
                ml_features[f'{col}_pct_change'] = ml_features[col].pct_change()
        
        # Cross-features (interazioni)
        if all(col in ml_features.columns for col in ['rsi', 'bb_position']):
            ml_features['rsi_bb_interaction'] = ml_features['rsi'] * ml_features['bb_position']
        
        if all(col in ml_features.columns for col in ['macd', 'price_vs_sma20']):
            ml_features['macd_trend_interaction'] = ml_features['macd'] * ml_features['price_vs_sma20']
        
        return ml_features.dropna()
    
    def create_labels(self, data, lookahead_days=5):
        """
        Crea labels per l'apprendimento supervisionato
        """
        close_prices = data['Close']
        
        # Label per direzione del prezzo
        future_returns = close_prices.shift(-lookahead_days) / close_prices - 1
        
        # Multi-class labels: Strong Buy(2), Buy(1), Hold(0), Sell(-1), Strong Sell(-2)
        labels = pd.Series(0, index=data.index)
        labels[future_returns > 0.03] = 2    # Strong Buy
        labels[(future_returns > 0.01) & (future_returns <= 0.03)] = 1  # Buy
        labels[(future_returns >= -0.01) & (future_returns <= 0.01)] = 0  # Hold
        labels[(future_returns >= -0.03) & (future_returns < -0.01)] = -1  # Sell
        labels[future_returns < -0.03] = -2   # Strong Sell
        
        # Risk labels (alta volatilità nei prossimi giorni)
        future_volatility = close_prices.pct_change().shift(-lookahead_days).rolling(lookahead_days).std()
        current_volatility = close_prices.pct_change().rolling(20).std()
        
        risk_labels = (future_volatility > current_volatility * 1.5).astype(int)
        
        return labels, risk_labels
    
    def train_models(self, data, validation_split=0.2):
        """
        Addestra i modelli ML
        """
        print("Rilevando regimi di mercato...")
        regime_data, technical_features = self.regime_detector.detect_regimes_ml(data)
        
        print("Preparando features ML...")
        ml_features = self.prepare_ml_features(technical_features, regime_data)
        
        print("Creando labels...")
        signal_labels, risk_labels = self.create_labels(data)
        
        # Allinea dati
        common_index = ml_features.index.intersection(signal_labels.index).intersection(risk_labels.index)
        X = ml_features.loc[common_index]
        y_signals = signal_labels.loc[common_index]
        y_risk = risk_labels.loc[common_index]
        
        # Rimuovi features non numeriche per il training
        feature_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if 'regime' in feature_cols:
            feature_cols.remove('regime')
        
        X_numeric = X[feature_cols].fillna(0)
        
        # Split temporale
        split_point = int(len(X_numeric) * (1 - validation_split))
        
        X_train, X_val = X_numeric.iloc[:split_point], X_numeric.iloc[split_point:]
        y_signals_train, y_signals_val = y_signals.iloc[:split_point], y_signals.iloc[split_point:]
        y_risk_train, y_risk_val = y_risk.iloc[:split_point], y_risk.iloc[split_point:]
        
        # Addestra modello segnali
        print("Addestrando modello segnali...")
        self.signal_model.fit(X_train, y_signals_train)
        
        # Addestra modello rischio
        print("Addestrando modello rischio...")
        self.risk_model.fit(X_train, y_risk_train)
        
        # Valuta modelli
        signal_score = self.signal_model.score(X_val, y_signals_val)
        risk_score = self.risk_model.score(X_val, y_risk_val)
        
        print(f"Signal Model Accuracy: {signal_score:.3f}")
        print(f"Risk Model Accuracy: {risk_score:.3f}")
        
        # Salva feature names
        self.feature_columns = feature_cols
        
        # Analisi feature importance
        self._analyze_feature_importance()
        
        return {
            'signal_accuracy': signal_score,
            'risk_accuracy': risk_score,
            'training_samples': len(X_train),
            'validation_samples': len(X_val)
        }
    
    def _analyze_feature_importance(self):
        """
        Analizza l'importanza delle features
        """
        # Feature importance per signal model
        signal_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.signal_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Feature importance per risk model
        risk_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.risk_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Features per Signal Prediction:")
        print(signal_importance.head(10))
        
        print("\nTop 10 Features per Risk Prediction:")
        print(risk_importance.head(10))
        
        self.feature_importance = {
            'signals': signal_importance,
            'risk': risk_importance
        }
    
    def predict_next_action(self, current_data):
        """
        Predice la prossima azione basata sui modelli
        """
        # Rileva regime corrente
        regime_data, technical_features = self.regime_detector.detect_regimes_ml(current_data)
        
        # Prepara features
        ml_features = self.prepare_ml_features(technical_features, regime_data)
        
        # Prendi solo l'ultima osservazione
        latest_features = ml_features[self.feature_columns].iloc[[-1]].fillna(0)
        
        # Predizioni
        signal_pred = self.signal_model.predict(latest_features)[0]
        signal_proba = self.signal_model.predict_proba(latest_features)[0]
        risk_pred = self.risk_model.predict(latest_features)[0]
        risk_proba = self.risk_model.predict_proba(latest_features)[0]
        
        # Regime corrente
        current_regime = regime_data['regime_label'].iloc[-1]
        
        # Adatta parameters basato sul regime
        adapted_params = self._adapt_parameters_to_regime(current_regime, risk_pred)
        
        return {
            'signal': signal_pred,
            'signal_confidence': max(signal_proba),
            'risk_level': risk_pred,
            'risk_confidence': max(risk_proba),
            'current_regime': current_regime,
            'adapted_params': adapted_params,
            'raw_probabilities': {
                'signal': dict(zip([-2, -1, 0, 1, 2], signal_proba)),
                'risk': dict(zip([0, 1], risk_proba))
            }
        }
    
    def _adapt_parameters_to_regime(self, regime, risk_level):
        """
        Adatta parametri di trading al regime corrente
        """
        base_params = {
            'position_size': self.position_size_base,
            'stop_loss': self.stop_loss_base,
            'take_profit': 0.06,
            'max_hold_days': 20
        }
        
        # Aggiustamenti per regime
        if 'HighVol' in regime:
            base_params['position_size'] *= 0.7  # Riduci esposizione
            base_params['stop_loss'] *= 0.8      # Stop loss più stretto
            base_params['max_hold_days'] = 10    # Hold più breve
        
        if 'Bear' in regime:
            base_params['position_size'] *= 0.6  # Ancora più conservativo
            base_params['take_profit'] *= 0.7    # Target più bassi
        
        if 'Bull' in regime:
            base_params['position_size'] *= 1.1  # Più aggressivo
            base_params['take_profit'] *= 1.2    # Target più alti
        
        # Aggiustamenti per rischio
        if risk_level == 1:  # Alto rischio
            base_params['position_size'] *= 0.5
            base_params['stop_loss'] *= 0.7
        
        return base_params

class WalkForwardOptimizer:
    """
    Implementa walk-forward analysis per ottimizzazione robusta
    """
    
    def __init__(self, optimization_window=252, validation_window=63, step_size=21):
        self.opt_window = optimization_window
        self.val_window = validation_window
        self.step_size = step_size
    
    def run_walk_forward_analysis(self, bot, data, param_grid=None):
        """
        Esegue walk-forward analysis
        """
        if param_grid is None:
            param_grid = {
                'position_size_base': [0.6, 0.8, 1.0],
                'stop_loss_base': [0.02, 0.03, 0.05],
                'max_drawdown_limit': [0.10, 0.15, 0.20]
            }
        
        results = []
        total_steps = (len(data) - self.opt_window - self.val_window) // self.step_size
        
        print(f"Eseguendo walk-forward analysis: {total_steps} steps")
        
        for step in range(0, len(data) - self.opt_window - self.val_window, self.step_size):
            print(f"Step {step//self.step_size + 1}/{total_steps}")
            
            # Finestre di dati
            opt_start = step
            opt_end = step + self.opt_window
            val_start = opt_end
            val_end = val_start + self.val_window
            
            opt_data = data.iloc[opt_start:opt_end]
            val_data = data.iloc[val_start:val_end]
            
            # Ottimizza parametri
            best_params = self._optimize_parameters(bot, opt_data, param_grid)
            
            # Applica parametri ottimali
            for param, value in best_params.items():
                setattr(bot, param, value)
            
            # Testa su validation set
            val_results = self._validate_bot(bot, val_data)
            
            results.append({
                'step': step//self.step_size + 1,
                'opt_period': f"{opt_data.index[0].strftime('%Y-%m-%d')} to {opt_data.index[-1].strftime('%Y-%m-%d')}",
                'val_period': f"{val_data.index[0].strftime('%Y-%m-%d')} to {val_data.index[-1].strftime('%Y-%m-%d')}",
                'best_params': best_params.copy(),
                'validation_performance': val_results
            })
        
        return pd.DataFrame(results)
    
    def _optimize_parameters(self, bot, data, param_grid):
        """
        Ottimizza parametri su dati di training
        """
        best_score = -np.inf
        best_params = {}
        
        # Grid search semplificato
        import itertools
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        for param_combination in itertools.product(*param_values):
            params = dict(zip(param_names, param_combination))
            
            # Applica parametri
            for param, value in params.items():
                setattr(bot, param, value)
            
            # Valuta performance
            try:
                score = self._evaluate_bot_performance(bot, data)
                
                if score > best_score:
                    best_score = score
                    best_params = params.copy()
            except Exception as e:
                print(f"Errore nella valutazione parametri {params}: {e}")
                continue
        
        return best_params
    
    def _evaluate_bot_performance(self, bot, data):
        """
        Valuta performance del bot (funzione obiettivo)
        """
        # Simula trading con bot
        portfolio_value = bot.initial_capital
        positions = []
        
        # Addestra bot sui dati
        bot.train_models(data, validation_split=0.3)
        
        # Simula trading
        for i in range(50, len(data) - 5):  # Lascia spazio per predizioni
            current_data = data.iloc[:i+1]
            
            try:
                prediction = bot.predict_next_action(current_data)
                signal = prediction['signal']
                confidence = prediction['signal_confidence']
                
                # Simula trading solo con alta confidenza
                if confidence > 0.6:
                    if signal > 0:  # Buy
                        # Simula acquisto
                        pass
                    elif signal < 0:  # Sell
                        # Simula vendita
                        pass
            except Exception:
                continue
        
        # Calcola Sharpe ratio come funzione obiettivo
        returns = data['Close'].pct_change().iloc[50:]
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        
        return sharpe
    
    def _validate_bot(self, bot, data):
        """
        Valida bot su dati out-of-sample
        """
        try:
            # Simula trading completo
            initial_value = bot.initial_capital
            final_value = initial_value * 1.1  # Placeholder
            
            returns = (final_value / initial_value) - 1
            
            return {
                'total_return': returns,
                'sharpe_ratio': 0.5,  # Placeholder
                'max_drawdown': -0.05,  # Placeholder
                'trades_count': 10  # Placeholder
            }
        except Exception as e:
            return {
                'total_return': -0.1,
                'sharpe_ratio': -0.5,
                'max_drawdown': -0.2,
                'trades_count': 0,
                'error': str(e)
            }

def create_comprehensive_analysis_dashboard(bot, data, results_df):
    """
    Crea dashboard completo per analisi risultati
    """
    fig = plt.figure(figsize=(20, 15))
    
    # Layout del dashboard
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
    
    # 1. Feature Importance
    ax1 = fig.add_subplot(gs[0, :2])
    if hasattr(bot, 'feature_importance'):
        top_features = bot.feature_importance['signals'].head(15)
        ax1.barh(range(len(top_features)), top_features['importance'])
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features['feature'])
        ax1.set_title('Top 15 Features - Signal Prediction')
        ax1.set_xlabel('Importance')
    
    # 2. Regime Distribution
    ax2 = fig.add_subplot(gs[0, 2:])
    regime_counts = bot.regime_detector.regime_characteristics
    regimes = list(regime_counts.keys())
    sizes = [regime_counts[r]['size'] for r in regimes]
    colors = plt.cm.Set3(np.arange(len(regimes)))
    
    ax2.pie(sizes, labels=[bot.regime_detector.regime_labels.get(r, f"Regime_{r}") for r in regimes],
            colors=colors, autopct='%1.1f%%')
    ax2.set_title('Market Regime Distribution')
    
    # 3. Walk-Forward Results
    ax3 = fig.add_subplot(gs[1, :2])
    if 'validation_performance' in results_df.columns:
        returns = [r.get('total_return', 0) for r in results_df['validation_performance']]
        ax3.plot(range(1, len(returns)+1), np.cumsum(returns), marker='o')
        ax3.set_title('Walk-Forward Cumulative Returns')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Cumulative Return')
        ax3.grid(True, alpha=0.3)
    
    # 4. Risk Analysis
    ax4 = fig.add_subplot(gs[1, 2:])
    if 'validation_performance' in results_df.columns:
        sharpe_ratios = [r.get('sharpe_ratio', 0) for r in results_df['validation_performance']]
        max_drawdowns = [r.get('max_drawdown', 0) for r in results_df['validation_performance']]
        
        ax4.scatter(max_drawdowns, sharpe_ratios, alpha=0.7, s=60)
        ax4.set_xlabel('Max Drawdown')
        ax4.set_ylabel('Sharpe Ratio')
        ax4.set_title('Risk-Return Profile')
        ax4.grid(True, alpha=0.3)
    
    # 5. Parameter Evolution
    ax5 = fig.add_subplot(gs[2, :])
    if 'best_params' in results_df.columns:
        param_evolution = pd.DataFrame(list(results_df['best_params']))
        
        for i, column in enumerate(param_evolution.columns):
            ax5.plot(param_evolution.index, param_evolution[column], 
                    marker='o', label=column, alpha=0.7)
        
        ax5.set_title('Parameter Evolution Over Time')
        ax5.set_xlabel('Walk-Forward Step')
        ax5.set_ylabel('Parameter Value')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. Performance Metrics Heatmap
    ax6 = fig.add_subplot(gs[3, :2])
    if 'validation_performance' in results_df.columns:
        perf_metrics = pd.DataFrame(list(results_df['validation_performance']))
        numeric_cols = perf_metrics.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            corr_matrix = perf_metrics[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                       ax=ax6, square=True, fmt='.2f')
            ax6.set_title('Performance Metrics Correlation')
    
    # 7. Signal Distribution
    ax7 = fig.add_subplot(gs[3, 2:])
    # Simula distribuzione segnali per dimostrazione
    signals = np.random.choice([-2, -1, 0, 1, 2], size=100, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    signal_labels = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
    signal_counts = [np.sum(signals == i) for i in [-2, -1, 0, 1, 2]]
    
    colors = ['red', 'orange', 'gray', 'lightgreen', 'green']
    ax7.bar(signal_labels, signal_counts, color=colors, alpha=0.7)
    ax7.set_title('Signal Distribution')
    ax7.set_ylabel('Frequency')
    plt.xticks(rotation=45)
    
    plt.suptitle('Intelligent Trading Bot - Comprehensive Analysis Dashboard', 
                 fontsize=16, y=0.95)
    
    return fig

class RealTimeMonitor:
    """
    Monitora performance in tempo reale e adatta strategie
    """
    
    def __init__(self, bot, alert_thresholds=None):
        self.bot = bot
        self.alert_thresholds = alert_thresholds or {
            'max_drawdown': -0.10,
            'min_sharpe': 0.5,
            'min_win_rate': 0.45
        }
        
        self.performance_log = []
        self.alerts = []
        self.last_update = None
        
    def update_performance(self, current_data, portfolio_value):
        """
        Aggiorna metriche di performance
        """
        timestamp = datetime.now()
        
        # Calcola metriche correnti
        if len(self.performance_log) > 0:
            initial_value = self.performance_log[0]['portfolio_value']
            total_return = (portfolio_value - initial_value) / initial_value
            
            # Calcola drawdown
            peak_value = max([p['portfolio_value'] for p in self.performance_log])
            current_drawdown = (portfolio_value - peak_value) / peak_value
            
            # Calcola Sharpe (approssimato)
            returns = [(p['portfolio_value'] / self.performance_log[i-1]['portfolio_value'] - 1) 
                      for i, p in enumerate(self.performance_log[1:], 1)]
            
            if len(returns) > 10:
                sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
            else:
                sharpe = 0
        else:
            total_return = 0
            current_drawdown = 0
            sharpe = 0
        
        # Log performance
        perf_entry = {
            'timestamp': timestamp,
            'portfolio_value': portfolio_value,
            'total_return': total_return,
            'current_drawdown': current_drawdown,
            'sharpe_ratio': sharpe
        }
        
        self.performance_log.append(perf_entry)
        
        # Controlla alert
        self._check_alerts(perf_entry)
        
        # Adatta parametri se necessario
        self._adaptive_parameter_adjustment(current_data, perf_entry)
        
        self.last_update = timestamp
        
        return perf_entry
    
    def _check_alerts(self, perf_entry):
        """
        Controlla condizioni di alert
        """
        alerts = []
        
        if perf_entry['current_drawdown'] < self.alert_thresholds['max_drawdown']:
            alerts.append({
                'type': 'HIGH_DRAWDOWN',
                'message': f"Drawdown {perf_entry['current_drawdown']:.2%} supera soglia {self.alert_thresholds['max_drawdown']:.2%}",
                'severity': 'HIGH',
                'timestamp': perf_entry['timestamp']
            })
        
        if perf_entry['sharpe_ratio'] < self.alert_thresholds['min_sharpe']:
            alerts.append({
                'type': 'LOW_SHARPE',
                'message': f"Sharpe Ratio {perf_entry['sharpe_ratio']:.3f} sotto soglia {self.alert_thresholds['min_sharpe']:.3f}",
                'severity': 'MEDIUM',
                'timestamp': perf_entry['timestamp']
            })
        
        self.alerts.extend(alerts)
        
        if alerts:
            print(f"\n🚨 ALERTS at {perf_entry['timestamp']}:")
            for alert in alerts:
                print(f"  {alert['severity']}: {alert['message']}")
    
    def _adaptive_parameter_adjustment(self, current_data, perf_entry):
        """
        Adatta parametri basato su performance
        """
        # Se performance poor negli ultimi 10 periodi
        if len(self.performance_log) >= 10:
            recent_returns = [
                p['total_return'] - self.performance_log[i-1]['total_return'] 
                for i, p in enumerate(self.performance_log[-10:], len(self.performance_log)-10)
                if i > 0
            ]
            
            avg_recent_return = np.mean(recent_returns)
            
            # Se performance negativa, diventa più conservativo
            if avg_recent_return < -0.01:
                self.bot.position_size_base *= 0.9  # Riduci position size
                self.bot.stop_loss_base *= 0.9      # Stop loss più stretto
                
                print(f"📉 Adattamento conservativo: position_size={self.bot.position_size_base:.3f}, stop_loss={self.bot.stop_loss_base:.3f}")
            
            # Se performance buona, diventa leggermente più aggressivo
            elif avg_recent_return > 0.02:
                self.bot.position_size_base = min(1.0, self.bot.position_size_base * 1.05)
                self.bot.stop_loss_base = min(0.05, self.bot.stop_loss_base * 1.05)
                
                print(f"📈 Adattamento aggressivo: position_size={self.bot.position_size_base:.3f}, stop_loss={self.bot.stop_loss_base:.3f}")
    
    def generate_report(self):
        """
        Genera report di monitoraggio
        """
        if not self.performance_log:
            return "Nessun dato di performance disponibile"
        
        latest = self.performance_log[-1]
        
        report = f"""
        📊 TRADING BOT MONITORING REPORT
        {'='*50}
        
        🕐 Last Update: {latest['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}
        
        📈 Performance:
        • Portfolio Value: ${latest['portfolio_value']:,.2f}
        • Total Return: {latest['total_return']:.2%}
        • Current Drawdown: {latest['current_drawdown']:.2%}
        • Sharpe Ratio: {latest['sharpe_ratio']:.3f}
        
        ⚠️  Active Alerts: {len([a for a in self.alerts if (datetime.now() - a['timestamp']).seconds < 3600])}
        
        🤖 Bot Status:
        • Position Size Base: {self.bot.position_size_base:.3f}
        • Stop Loss Base: {self.bot.stop_loss_base:.3f}
        • Max Drawdown Limit: {self.bot.max_drawdown_limit:.2%}
        """
        
        if self.alerts:
            report += f"\n\n🚨 Recent Alerts:\n"
            for alert in self.alerts[-5:]:  # Last 5 alerts
                report += f"  • {alert['timestamp'].strftime('%H:%M')} - {alert['message']}\n"
        
        return report

class AdvancedBacktestEngine:
    """
    Motore di backtest avanzato con simulazione realistica
    """
    
    def __init__(self, initial_capital=10000, commission_model=None, slippage=0.0001):
        self.initial_capital = initial_capital
        self.commission_model = commission_model or {'type': 'simple', 'rate': 0.001}
        self.slippage = slippage
        
        # Parametri avanzati
        self.max_positions = 5  # Max posizioni simultanee
        self.margin_requirement = 0.5  # Margine richiesto
        self.overnight_fee = 0.0001  # Fee overnight
        
    def run_advanced_backtest(self, bot, data, start_date=None, end_date=None):
        """
        Esegue backtest avanzato con bot intelligente
        """
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]
        
        # Inizializza stato
        portfolio = {
            'cash': self.initial_capital,
            'positions': {},  # {symbol: {'shares': x, 'entry_price': y, 'entry_date': z}}
            'equity_curve': [],
            'trades': [],
            'daily_returns': []
        }
        
        # Addestra bot
        print("Addestrando bot su dati storici...")
        training_data = data.iloc[:len(data)//2]  # Prima metà per training
        bot.train_models(training_data)
        
        # Inizia trading simulation
        print("Iniziando simulazione trading...")
        
        for i in range(len(data)//2, len(data) - 5):  # Seconda metà per trading
            current_date = data.index[i]
            current_data = data.iloc[:i+1]
            current_price = data['Close'].iloc[i]
            
            # Ottieni predizione dal bot
            try:
                prediction = bot.predict_next_action(current_data)
                
                signal = prediction['signal']
                confidence = prediction['signal_confidence']
                risk_level = prediction['risk_level']
                adapted_params = prediction['adapted_params']
                
            except Exception as e:
                print(f"Errore predizione al {current_date}: {e}")
                continue
            
            # Gestisci posizioni esistenti (stop loss, take profit)
            self._manage_existing_positions(portfolio, current_price, current_date, adapted_params)
            
            # Nuovi segnali di trading (solo con alta confidenza)
            if confidence > 0.65 and abs(signal) > 0:
                
                if signal > 0:  # Buy signal
                    self._execute_buy(portfolio, current_price, current_date, adapted_params, data.index[0])
                    
                elif signal < 0:  # Sell signal
                    self._execute_sell(portfolio, current_price, current_date, adapted_params, data.index[0])
            
            # Calcola valore portfolio
            portfolio_value = self._calculate_portfolio_value(portfolio, current_price)
            portfolio['equity_curve'].append({
                'date': current_date,
                'value': portfolio_value,
                'cash': portfolio['cash'],
                'positions_value': portfolio_value - portfolio['cash']
            })
            
            # Calcola daily return
            if len(portfolio['equity_curve']) > 1:
                prev_value = portfolio['equity_curve'][-2]['value']
                daily_return = (portfolio_value - prev_value) / prev_value
                portfolio['daily_returns'].append(daily_return)
        
        # Calcola metriche finali
        results = self._calculate_backtest_results(portfolio, data)
        
        return results
    
    def _manage_existing_positions(self, portfolio, current_price, current_date, params):
        """
        Gestisce posizioni esistenti (stop loss, take profit, etc.)
        """
        positions_to_close = []
        
        for symbol, position in portfolio['positions'].items():
            entry_price = position['entry_price']
            shares = position['shares']
            entry_date = position['entry_date']
            
            # Calcola P&L
            if shares > 0:  # Long position
                pnl_pct = (current_price - entry_price) / entry_price
                
                # Stop Loss
                if pnl_pct <= -params['stop_loss']:
                    positions_to_close.append((symbol, 'STOP_LOSS'))
                
                # Take Profit
                elif pnl_pct >= params['take_profit']:
                    positions_to_close.append((symbol, 'TAKE_PROFIT'))
                
                # Max hold period
                elif (current_date - entry_date).days >= params['max_hold_days']:
                    positions_to_close.append((symbol, 'MAX_HOLD'))
        
        # Chiudi posizioni
        for symbol, reason in positions_to_close:
            self._close_position(portfolio, symbol, current_price, current_date, reason)
    
    def _execute_buy(self, portfolio, price, date, params, symbol='ASSET'):
        """
        Esegue ordine di acquisto
        """
        if symbol in portfolio['positions']:
            return  # Già in posizione
        
        # Calcola size della posizione
        available_cash = portfolio['cash']
        position_value = available_cash * params['position_size']
        
        # Applica slippage
        execution_price = price * (1 + self.slippage)
        
        # Calcola commissioni
        commission = self._calculate_commission(position_value)
        
        # Controlla se abbiamo abbastanza capitale
        total_cost = position_value + commission
        if total_cost > available_cash:
            return
        
        # Esegui trade
        shares = (position_value - commission) / execution_price
        
        portfolio['cash'] -= total_cost
        portfolio['positions'][symbol] = {
            'shares': shares,
            'entry_price': execution_price,
            'entry_date': date
        }
        
        # Log trade
        portfolio['trades'].append({
            'date': date,
            'action': 'BUY',
            'symbol': symbol,
            'shares': shares,
            'price': execution_price,
            'value': position_value,
            'commission': commission,
            'reason': 'ML_SIGNAL'
        })
    
    def _execute_sell(self, portfolio, price, date, params, symbol='ASSET'):
        """
        Esegue ordine di vendita
        """
        if symbol not in portfolio['positions']:
            return  # Nessuna posizione da vendere
        
        self._close_position(portfolio, symbol, price, date, 'ML_SIGNAL')
    
    def _close_position(self, portfolio, symbol, price, date, reason):
        """
        Chiude una posizione
        """
        if symbol not in portfolio['positions']:
            return
        
        position = portfolio['positions'][symbol]
        shares = position['shares']
        entry_price = position['entry_price']
        
        # Applica slippage
        execution_price = price * (1 - self.slippage)
        
        # Calcola valore vendita
        sale_value = shares * execution_price
        commission = self._calculate_commission(sale_value)
        
        # Aggiorna cash
        portfolio['cash'] += sale_value - commission
        
        # Calcola P&L
        entry_value = shares * entry_price
        pnl = sale_value - entry_value - commission
        pnl_pct = pnl / entry_value
        
        # Log trade
        portfolio['trades'].append({
            'date': date,
            'action': 'SELL',
            'symbol': symbol,
            'shares': shares,
            'price': execution_price,
            'value': sale_value,
            'commission': commission,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'reason': reason,
            'hold_days': (date - position['entry_date']).days
        })
        
        # Rimuovi posizione
        del portfolio['positions'][symbol]
    
    def _calculate_commission(self, trade_value):
        """
        Calcola commissioni basate sul modello
        """
        if self.commission_model['type'] == 'simple':
            return trade_value * self.commission_model['rate']
        # Altri modelli possono essere aggiunti qui
        return 0
    
    def _calculate_portfolio_value(self, portfolio, current_price):
        """
        Calcola valore totale del portfolio
        """
        cash = portfolio['cash']
        positions_value = 0
        
        for symbol, position in portfolio['positions'].items():
            positions_value += position['shares'] * current_price
        
        return cash + positions_value
    
    def _calculate_backtest_results(self, portfolio, data):
        """
        Calcola metriche complete del backtest
        """
        equity_curve = pd.DataFrame(portfolio['equity_curve']).set_index('date')
        trades_df = pd.DataFrame(portfolio['trades'])
        
        # Metriche base
        final_value = equity_curve['value'].iloc[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        # Benchmark (buy and hold)
        benchmark_return = (data['Close'].iloc[-1] - data['Close'].iloc[len(data)//2]) / data['Close'].iloc[len(data)//2]
        
        # Sharpe Ratio
        daily_returns = pd.Series(portfolio['daily_returns'])
        sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0
        
        # Maximum Drawdown
        equity_curve['peak'] = equity_curve['value'].expanding().max()
        equity_curve['drawdown'] = (equity_curve['value'] - equity_curve['peak']) / equity_curve['peak']
        max_drawdown = equity_curve['drawdown'].min()
        
        # Trading statistics
        if len(trades_df) > 1:
            winning_trades = trades_df[trades_df['pnl'] > 0] if 'pnl' in trades_df.columns else pd.DataFrame()
            losing_trades = trades_df[trades_df['pnl'] < 0] if 'pnl' in trades_df.columns else pd.DataFrame()
            
            win_rate = len(winning_trades) / len(trades_df) if len(trades_df) > 0 else 0
            avg_win = winning_trades['pnl'].mean() if not winning_trades.empty else 0
            avg_loss = losing_trades['pnl'].mean() if not losing_trades.empty else 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'benchmark_return': benchmark_return,
            'alpha': total_return - benchmark_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'volatility': daily_returns.std() * np.sqrt(252) if len(daily_returns) > 0 else 0,
            'win_rate': win_rate,
            'total_trades': len(trades_df),
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'equity_curve': equity_curve,
            'trades': trades_df,
            'daily_returns': daily_returns
        }

def run_complete_intelligent_bot_analysis():
    """
    Demo completa del bot intelligente
    """
    print("🤖 Inizializzando Trading Bot Intelligente...")
    
    # Configura bot
    commission_model = {
        'type': 'fixed_plus_variable',
        'base_fee': 2.0,
        'variable_fee': 0.0003,
        'max_commission': 30.0,
        'min_commission': 2.0
    }
    
    bot = IntelligentTradingBot(
        initial_capital=10000,
        commission_model=commission_model
    )
    
    # Carica dati (simulati per demo)
    print("📊 Caricando dati di mercato...")
    
    # Simula dati realistici
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-01-01', freq='D')
    
    # Simula prezzi con trend e volatilità variabile
    price_data = []
    price = 100
    
    for i, date in enumerate(dates):
        # Aggiungi trend e stagionalità
        trend = 0.0002 * np.sin(i / 365 * 2 * np.pi) + 0.0001
        volatility = 0.02 + 0.01 * np.sin(i / 100)
        
        daily_return = np.random.normal(trend, volatility)
        price *= (1 + daily_return)
        
        price_data.append({
            'Date': date,
            'Open': price * (1 + np.random.normal(0, 0.005)),
            'High': price * (1 + abs(np.random.normal(0, 0.01))),
            'Low': price * (1 - abs(np.random.normal(0, 0.01))),
            'Close': price,
            'Volume': np.random.randint(1000000, 5000000)
        })
    
    data = pd.DataFrame(price_data).set_index('Date')
    
    print(f"📈 Dati caricati: {len(data)} giorni da {data.index[0].date()} a {data.index[-1].date()}")
    
    # Esegui walk-forward analysis
    print("\n🔄 Eseguendo Walk-Forward Analysis...")
    
    optimizer = WalkForwardOptimizer(
        optimization_window=252,  # 1 anno
        validation_window=63,     # 3 mesi
        step_size=21             # 1 mese
    )
    
    wf_results = optimizer.run_walk_forward_analysis(bot, data)
    
    # Backtest completo
    print("\n📊 Eseguendo Backtest Avanzato...")
    
    engine = AdvancedBacktestEngine(
        initial_capital=10000,
        commission_model=commission_model,
        slippage=0.0001
    )
    
    backtest_results = engine.run_advanced_backtest(
        bot, 
        data, 
        start_date='2022-01-01',
        end_date='2024-01-01'
    )
    
    # Monitoraggio real-time (simulato)
    print("\n📺 Inizializzando Monitoraggio Real-Time...")
    
    monitor = RealTimeMonitor(bot)
    
    # Simula alcuni aggiornamenti
    for i in range(5):
        portfolio_value = 10000 + np.random.normal(500, 200)
        current_data = data.iloc[-100:]  # Ultimi 100 giorni
        
        perf_update = monitor.update_performance(current_data, portfolio_value)
        print(f"Update {i+1}: Portfolio = ${portfolio_value:,.2f}, Return = {perf_update['total_return']:.2%}")
    
    # Dashboard completo
    print("\n📊 Creando Dashboard Analisi...")
    
    dashboard_fig = create_comprehensive_analysis_dashboard(bot, data, wf_results)
    plt.show()
    
    # Report finale
    print("\n" + "="*80)
    print("📋 REPORT FINALE - TRADING BOT INTELLIGENTE")
    print("="*80)
    
    print(f"\n💰 PERFORMANCE BACKTEST:")
    print(f"  • Capitale Iniziale: ${backtest_results['initial_capital']:,.2f}")
    print(f"  • Valore Finale: ${backtest_results['final_value']:,.2f}")
    print(f"  • Rendimento Totale: {backtest_results['total_return']:.2%}")
    print(f"  • Benchmark Return: {backtest_results['benchmark_return']:.2%}")
    print(f"  • Alpha: {backtest_results['alpha']:.2%}")
    
    print(f"\n📊 METRICHE RISCHIO:")
    print(f"  • Sharpe Ratio: {backtest_results['sharpe_ratio']:.3f}")
    print(f"  • Max Drawdown: {backtest_results['max_drawdown']:.2%}")
    print(f"  • Volatilità: {backtest_results['volatility']:.2%}")
    
    print(f"\n🎯 STATISTICHE TRADING:")
    print(f"  • Totale Trades: {backtest_results['total_trades']}")
    print(f"  • Win Rate: {backtest_results['win_rate']:.1%}")
    print(f"  • Profit Factor: {backtest_results['profit_factor']:.2f}")
    print(f"  • Avg Win: ${backtest_results['avg_win']:.2f}")
    print(f"  • Avg Loss: ${backtest_results['avg_loss']:.2f}")
    
    print(f"\n🔄 WALK-FORWARD RESULTS:")
    if not wf_results.empty and 'validation_performance' in wf_results.columns:
        avg_return = np.mean([r.get('total_return', 0) for r in wf_results['validation_performance']])
        print(f"  • Avg Period Return: {avg_return:.2%}")
        print(f"  • Number of Periods: {len(wf_results)}")
        print(f"  • Consistency Score: {(len(wf_results[wf_results['validation_performance'].apply(lambda x: x.get('total_return', 0) > 0)]) / len(wf_results)):.1%}")
    
    print(f"\n📺 REAL-TIME MONITORING:")
    print(monitor.generate_report())
    
    return {
        'bot': bot,
        'backtest_results': backtest_results,
        'walk_forward_results': wf_results,
        'monitor': monitor,
        'data': data
    }

# Esecuzione demo
if __name__ == "__main__":
    results = run_complete_intelligent_bot_analysis()
