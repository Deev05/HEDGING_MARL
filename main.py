# main.py
import torch
import numpy as np
from training.train_hedger import MARLTrainer
from evaluation.compare_models import ModelEvaluator
import warnings
warnings.filterwarnings('ignore')

def main():
    print("="*50)
    print("MARL Hedging with Neural Greeks - Research Project")
    print("="*50)
    
    # Step 1: Train models
    print("\n[1/3] Training models...")
    
    # # Train baseline (no adversary)
    baseline_trainer = MARLTrainer(use_neural_adversary=False)
    baseline_trainer.train_curriculum(stages=1)  # Only stage 1
    baseline_trainer.save_models('models/baseline_hedger.pth')
    
    # # Train robust model (with adversary)
    robust_trainer = MARLTrainer(use_neural_adversary=True)
    robust_trainer.train_curriculum(stages=3)  # Full curriculum
    robust_trainer.save_models('models/robust_hedger.pth')
    
    # Step 2: Evaluate
    print("\n[2/3] Evaluating models...")
    evaluator = ModelEvaluator()
    
    model_paths = {
        'Baseline (No Adversary)': 'models/baseline_hedger.pth',
        'MARL-Robust': 'models/robust_hedger.pth'
    }
    
    results = evaluator.compare_all_models(model_paths)
    
    # Step 3: Generate results
    print("\n[3/3] Generating results...")
    
    # Print summary
    print("\n=== RESULTS SUMMARY ===")
    print(results.to_string())
    
    # Generate plots
    evaluator.plot_comparison(results)
    
    # Generate LaTeX table
    pivot = evaluator.generate_report_table(results)
    
    print("\n✅ Results saved to:")
    print("   - model_comparison.png")
    print("   - results_table.tex")
    
    # Print key findings
    print("\n=== KEY FINDINGS ===")
    baseline_vs_adversary = results[
        (results['model'] == 'Baseline (No Adversary)') & 
        (results['adversary'] == 'strategic')
    ]['mean_reward'].values[0]
    
    robust_vs_adversary = results[
        (results['model'] == 'MARL-Robust') & 
        (results['adversary'] == 'strategic')
    ]['mean_reward'].values[0]
    
    improvement = ((robust_vs_adversary - baseline_vs_adversary) / 
                   abs(baseline_vs_adversary)) * 100
    
    print(f"✅ MARL-Robust improves performance by {improvement:.1f}% against strategic adversaries")
    print(f"✅ Stealth score increased by {results[results['model']=='MARL-Robust']['stealth_score'].mean() - results[results['model']=='Baseline (No Adversary)']['stealth_score'].mean():.2f}")
    
    return results

if __name__ == "__main__":
    results = main()