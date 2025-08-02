"""
Script principale per avviare il progetto
"""
import sys
import os
from pathlib import Path
import argparse

# Aggiungi src al path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root))

def create_project_structure():
    """Crea la struttura delle cartelle del progetto"""
    folders = [
        "src", "src/strategies", "tests", "data", "data/raw", "data/processed", 
        "data/backtest_results", "config", "notebooks", "scripts", "reports",
        "reports/backtest_reports", "reports/performance_reports", 
        "reports/research_notes", "logs"
    ]
    
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
        
        # Crea file __init__.py per le cartelle Python
        if folder in ["src", "src/strategies", "tests"]:
            init_file = Path(folder) / "__init__.py"
            if not init_file.exists():
                init_file.write_text("# Auto-generated __init__.py\n")
    
    print("✅ Project structure created!")

def main():
    """Funzione principale"""
    parser = argparse.ArgumentParser(description='Intelligent Trading Bot Project')
    parser.add_argument('command', choices=['init', 'test', 'download', 'backtest'],
                       help='Command to run')
    parser.add_argument('--symbol', default='AAPL', help='Trading symbol')
    parser.add_argument('--quick', action='store_true', help='Run quick version')
    
    args = parser.parse_args()
    
    if args.command == 'init':
        print("🚀 Initializing Trading Bot Project...")
        create_project_structure()
        
        # Controlla dipendenze
        try:
            import numpy, pandas, matplotlib, yfinance
            print("✅ Core dependencies available")
        except ImportError as e:
            print(f"❌ Missing dependencies: {e}")
            print("   Run: pip install -r requirements.txt")
        
        print("\n📋 Next steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run quick test: python run_project.py test --quick")
        print("3. Download data: python run_project.py download")
        print("4. Run backtest: python run_project.py backtest")
    
    elif args.command == 'test':
        if args.quick:
            from tests.test_quick import run_quick_tests
            run_quick_tests()
        else:
            print("Running comprehensive tests...")
            print("⚠️  Full test suite not implemented in simplified version")
            print("   Use --quick for basic tests")
    
    elif args.command == 'download':
        from scripts.download_data import main as download_main
        sys.argv = ['download_data.py', '--symbols', args.symbol]
        download_main()
    
    elif args.command == 'backtest':
        from scripts.run_backtest import main as backtest_main
        sys.argv = ['run_backtest.py', '--symbol', args.symbol]
        backtest_main()
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()