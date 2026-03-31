# test_comparison.py
"""
Quick test for comparison module
"""

import sys

print("="*70)
print("Phase 4: Comparison Module Test")
print("="*70)

# Test imports
print("\n[1/3] Testing imports...")
try:
    from baseline_models import (
        DeltaNeutralHedger,
        BlackScholesHedger,
        StaticHedger,
        DeepHedgingAgent
    )
    from comparison_engine import ComparisonEngine
    from visualization import ComparisonVisualizer
    print("✅ All imports successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test baseline models
print("\n[2/3] Testing baseline models...")
try:
    delta = DeltaNeutralHedger()
    bs = BlackScholesHedger()
    static = StaticHedger()
    deep = DeepHedgingAgent()
    
    print(f"✅ All baseline models created")
    print(f"   • {delta.name}")
    print(f"   • {bs.name}")
    print(f"   • {static.name}")
    print(f"   • {deep.name}")
except Exception as e:
    print(f"❌ Baseline creation failed: {e}")

# Test dummy comparison
print("\n[3/3] Testing comparison with dummy data...")

import pandas as pd
import numpy as np

# Create dummy data
dates = pd.date_range(start='2024-01-01', periods=100)
market_data = pd.DataFrame({
    'date': dates,
    'price': 100 + np.cumsum(np.random.randn(100) * 0.5),
    'volatility': 0.2 + np.random.randn(100) * 0.02
})

option_params = {
    'strike': 100,
    'expiry_days': 30,
    'initial_price': 5,
    'type': 'call'
}

engine = ComparisonEngine(market_data, option_params)
results = engine.run_all_strategies()

# Add dummy MARL results
marl_dummy = {
    'final_pnl': 125000,
    'total_return': 0.125,
    'sharpe_ratio': 1.85,
    'max_drawdown': -0.08,
    'avg_hedge_error': 0.12,
    'win_rate': 0.62
}
results['MARL_Hedger'] = marl_dummy

viz = ComparisonVisualizer(results)
viz.plot_performance_summary(save_path='./test_comparison.png')

latex = viz.generate_latex_table()
print(f"✅ Comparison works")
print(f"   • Results: {len(results)} strategies")
print(f"   • Plot saved: test_comparison.png")
print(f"   • LaTeX table generated")
    


print("\n" + "="*70)
print("✅ Phase 4 tests complete!")
print("="*70)
print("\nRun the full comparison:")
print("python run_comparison.py")