"""
# 🤖 Intelligent Trading Bot

Advanced trading system with backtesting and risk management.

## 🚀 Quick Start

1. **Create project structure:**
   ```bash
   mkdir trading_bot_project
   cd trading_bot_project
   ```

2. **Copy all files from the artifact above into correct locations**

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize project:**
   ```bash
   python run_project.py init
   ```

5. **Run quick test:**
   ```bash
   python run_project.py test --quick
   ```

6. **Download sample data:**
   ```bash
   python run_project.py download --symbol AAPL
   ```

7. **Run your first backtest:**
   ```bash
   python run_project.py backtest --symbol AAPL
   ```

## 📁 File Structure

Copy each section above to the corresponding file:

```
trading_bot_project/
├── requirements.txt                 ← Copy from above
├── .gitignore                       ← Copy from above  
├── README.md                        ← Copy from above
├── run_project.py                   ← Copy from above
├── src/
│   ├── __init__.py                  ← Copy from above
│   ├── advanced_trading_system.py  ← Copy from artifact "Advanced Self-Learning Trading Bot"
│   ├── unified_backtesting.py      ← Copy from artifact "Unified Backtesting System"
│   ├── portfolio_risk_management.py ← Copy from artifact "Advanced Portfolio & Risk Management" 
│   └── strategies/
│       ├── __init__.py              ← Copy from above
│       └── custom_strategies.py    ← Copy from above
├── tests/
│   ├── __init__.py                  ← Copy from above
│   └── test_quick.py                ← Copy from above
├── config/
│   └── trading_config.py           ← Copy from above
├── data/
│   └── data_manager.py              ← Copy from above
└── scripts/
    ├── download_data.py             ← Copy from above
    └── run_backtest.py              ← Copy from above
```

## 🎯 Usage Examples

### Basic Backtesting
```python
python run_project.py backtest --symbol AAPL
```

### Download Multiple Assets
```python
python scripts/download_data.py --symbols AAPL GOOGL MSFT
```

### Test System
```python
python run_project.py test --quick
```

## ⚠️ Important Notes

- This is an educational trading system
- Always test thoroughly before any real trading
- Past performance doesn't guarantee future results
- Use paper trading first

## 🆘 Troubleshooting

1. **Import errors**: Make sure you're in the project root directory
2. **Missing modules**: Run `pip install -r requirements.txt`
3. **Data errors**: Check internet connection for data downloads

Happy Trading! 🚀📈
"""

# =============================================================================
# 🎯 ISTRUZIONI COMPLETE PER IL SETUP
# =============================================================================

print("""
🎯 ISTRUZIONI COMPLETE PER IL SETUP
======================================

STEP 1: CREA STRUTTURA CARTELLE
--------------------------------
mkdir trading_bot_project
cd trading_bot_project

mkdir -p src/strategies tests config data/raw data/processed scripts reports logs

STEP 2: COPIA I FILE
-------------------
Copia ogni sezione dell'artefatto sopra nel file corrispondente:

✅ OBBLIGATORI (copia questi per primi):
   📄 requirements.txt
   📄 run_project.py  
   📄 src/__init__.py
   📄 src/strategies/__init__.py
   📄 tests/__init__.py
   📄 config/trading_config.py
   📄 data/data_manager.py
   📄 tests/test_quick.py
   📄 scripts/download_data.py
   📄 scripts/run_backtest.py

🚀 SISTEMI AVANZATI (copia dai vecchi artefatti):
   📄 src/advanced_trading_system.py      ← Da "Advanced Self-Learning Trading Bot"
   📄 src/unified_backtesting.py          ← Da "Unified Backtesting System"  
   📄 src/portfolio_risk_management.py    ← Da "Advanced Portfolio & Risk Management"

STEP 3: INSTALLA DIPENDENZE
---------------------------
python -m venv venv
source venv/bin/activate  # Linux/Mac
# oppure: venv\\Scripts\\activate  # Windows

pip install -r requirements.txt

STEP 4: TEST INIZIALE
--------------------
python run_project.py init
python run_project.py test --quick

STEP 5: PRIMO BACKTEST
---------------------
python run_project.py download --symbol AAPL
python run_project.py backtest --symbol AAPL

🎉 SE TUTTO FUNZIONA, IL SISTEMA È PRONTO!
==========================================

📞 HELP: Se hai problemi, controlla che:
   - Tutti i file siano nelle cartelle giuste
   - requirements.txt sia installato
   - Sei nella cartella trading_bot_project/
   - Hai internet per scaricare dati

🚀 READY TO TRADE! (dopo testing approfondito)
""")
