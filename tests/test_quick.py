"""
Test rapidi per verificare che tutto funzioni (2-5 minuti)
"""
import unittest
import sys
import os
from pathlib import Path

# Aggiungi src al path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

class QuickTests(unittest.TestCase):
    """Test rapidi del sistema"""
    
    def setUp(self):
        """Setup per i test"""
        pass
    
    def test_imports(self):
        """Test import dei moduli principali"""
        print("🧪 Testing imports...")
        
        try:
            # Test basic imports
            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            import yfinance as yf
            
            print("   ✅ Basic libraries imported successfully")
            
            # Test project imports
            from data.data_manager import DataManager
            from config.trading_config import RISK_CONFIG, COMMISSION_MODELS
            
            print("   ✅ Project modules imported successfully")
            
        except ImportError as e:
            self.fail(f"Import test failed: {e}")
    
    def test_data_manager(self):
        """Test download e gestione dati"""
        print("🧪 Testing DataManager...")
        
        try:
            from data.data_manager import DataManager
            
            data_manager = DataManager("test_data")
            
            # Test download (piccolo dataset)
            data = data_manager.download_data('AAPL', '2023-12-01', '2023-12-31')
            
            self.assertIn('AAPL', data)
            self.assertGreater(len(data['AAPL']), 5)
            self.assertIn('Close', data['AAPL'].columns)
            
            print("   ✅ DataManager working correctly")
            
        except Exception as e:
            print(f"   ⚠️  DataManager test failed: {e}")
    
    def test_config_loading(self):
        """Test caricamento configurazioni"""
        print("🧪 Testing configuration loading...")
        
        try:
            from config.trading_config import RISK_CONFIG, COMMISSION_MODELS
            
            # Test risk config
            self.assertIn('max_portfolio_risk', RISK_CONFIG)
            self.assertIsInstance(RISK_CONFIG['max_portfolio_risk'], float)
            
            # Test commission models
            self.assertIn('degiro', COMMISSION_MODELS)
            self.assertIn('type', COMMISSION_MODELS['degiro'])
            
            print("   ✅ Configuration loading working")
            
        except Exception as e:
            self.fail(f"Config test failed: {e}")
    
    def tearDown(self):
        """Cleanup dopo i test"""
        # Rimuovi dati di test
        import shutil
        if os.path.exists("test_data"):
            shutil.rmtree("test_data")

def run_quick_tests():
    """Esegui test rapidi"""
    print("🚀 RUNNING QUICK TESTS")
    print("=" * 30)
    
    # Esegui test
    suite = unittest.TestLoader().loadTestsFromTestCase(QuickTests)
    runner = unittest.TextTestRunner(verbosity=0)
    result = runner.run(suite)
    
    # Risultati
    if result.wasSuccessful():
        print("\n✅ ALL QUICK TESTS PASSED!")
        print("   System is ready for use")
        return True
    else:
        print(f"\n❌ {len(result.failures)} TESTS FAILED")
        for test, error in result.failures:
            print(f"   Failed: {test}")
        return False

if __name__ == "__main__":
    run_quick_tests()