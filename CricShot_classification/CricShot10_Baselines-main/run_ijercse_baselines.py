#!/usr/bin/env python3
"""
Script to run the IJERCSE paper implementations:
- CNN + RNN
- Attention Networks  
- Vision Transformer

Based on: "Classification of Cricket Shots from Cricket Videos using Deep Learning Models"
IJERCSE Volume 11 Issue 05 May 2024
"""

import os
import sys
import torch
import subprocess
from pathlib import Path
from common.evaluation_utils import compare_baselines, save_results
import json

def run_baseline_script(script_path, model_name):
    """
    Run a baseline script and capture its output
    
    Args:
        script_path: Path to the baseline script
        model_name: Name of the model for identification
        
    Returns:
        Tuple of (return_code, results_file_path)
    """
    print(f"\n{'='*60}")
    print(f"RUNNING {model_name.upper()}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([sys.executable, script_path], 
                              cwd=Path(__file__).parent, 
                              capture_output=False,
                              text=True)
        
        if result.returncode == 0:
            print(f"\n✅ {model_name} completed successfully")
            # Find the latest results file
            results_dir = Path("results")
            if results_dir.exists():
                # Create search pattern based on model name
                if "cnn" in model_name.lower() and "rnn" in model_name.lower():
                    pattern = "ijercse_cnn_rnn*"
                elif "attention" in model_name.lower():
                    pattern = "ijercse_attention_networks*"
                elif "transformer" in model_name.lower():
                    pattern = "ijercse_vision_transformer*"
                else:
                    pattern = f"ijercse*{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}*"
                
                results_files = list(results_dir.glob(pattern))
                latest_file = max(results_files, key=lambda x: x.stat().st_mtime) if results_files else None
                return result.returncode, str(latest_file) if latest_file else None
            else:
                return result.returncode, None
        else:
            print(f"\n❌ {model_name} failed with return code: {result.returncode}")
            return result.returncode, None
        
    except Exception as e:
        print(f"\n❌ Error running {model_name}: {str(e)}")
        return 1, None

def main():
    """
    Main function to run IJERCSE paper implementations
    """
    print("🚀 IJERCSE Paper Implementation: Cricket Shot Classification")
    print("Paper: 'Classification of Cricket Shots from Cricket Videos using Deep Learning Models'")
    print("Published: IJERCSE Volume 11 Issue 05 May 2024")
    print(f"Using fixed seed: 27 for reproducible results")
    print(f"Dataset: /home/st/common_dataset/CricShot10")
    print(f"Expected accuracies from paper:")
    print(f"  - CNN + RNN: 99.2%")
    print(f"  - Attention Networks: 99.19%")
    print(f"  - Vision Transformer: 98.9%")
    
    # Define IJERCSE baselines
    baselines = [
        {
            'script': 'ijercse_cnn_rnn.py',
            'name': 'IJERCSE CNN+RNN',
            'description': 'CNN + RNN model as described in IJERCSE paper'
        },
        {
            'script': 'ijercse_attention.py',
            'name': 'IJERCSE Attention Networks', 
            'description': 'Attention Networks with bidirectional LSTM as per IJERCSE paper'
        },
        {
            'script': 'ijercse_vit.py',
            'name': 'IJERCSE Vision Transformer',
            'description': 'Vision Transformer + RNN model as described in IJERCSE paper'
        }
    ]
    
    results = []
    successful_runs = []
    result_files = []
    
    for baseline in baselines:
        script_path = baseline['script']
        model_name = baseline['name']
        
        print(f"\n🔍 About to run: {model_name}")
        print(f"   Description: {baseline['description']}")
        print(f"   Script: {script_path}")
        
        # Check if script exists
        if not os.path.exists(script_path):
            print(f"❌ Script not found: {script_path}")
            continue
            
        # Run the baseline
        return_code, results_file = run_baseline_script(script_path, model_name)
        
        if return_code == 0:
            successful_runs.append(model_name)
            if results_file and os.path.exists(results_file):
                with open(results_file, 'r') as f:
                    result_data = json.load(f)
                    results.append(result_data)
                    result_files.append(results_file)
        else:
            print(f"⚠️  {model_name} failed, skipping from comparison")
    
    print(f"\n📊 IJERCSE PAPER IMPLEMENTATION SUMMARY")
    print(f"{'='*70}")
    print(f"Total models attempted: {len(baselines)}")
    print(f"Successful runs: {len(successful_runs)}")
    
    if successful_runs:
        print(f"\nSuccessfully completed models:")
        for model_name in successful_runs:
            print(f"  ✅ {model_name}")
    
    if len(successful_runs) < len(baselines):
        failed_runs = [b['name'] for b in baselines if b['name'] not in successful_runs]
        print(f"\nFailed models:")
        for model_name in failed_runs:
            print(f"  ❌ {model_name}")
    
    # Compare baselines if we have results from multiple models
    if len(results) > 1:
        print(f"\n📈 COMPARING RESULTS WITH PAPER BENCHMARKS")
        print(f"{'='*70}")
        compare_baselines(results, successful_runs)
        
        print(f"\n🎯 PAPER COMPARISON:")
        print(f"{'Model':<30} {'Our Result':<12} {'Paper Result':<12} {'Difference':<10}")
        print("-" * 70)
        
        paper_results = {
            'IJERCSE CNN+RNN': 99.2,
            'IJERCSE Attention Networks': 99.19, 
            'IJERCSE Vision Transformer': 98.9
        }
        
        for i, model_name in enumerate(successful_runs):
            if i < len(results):
                our_acc = results[i]['accuracy'] * 100
                paper_acc = paper_results.get(model_name, 0)
                diff = our_acc - paper_acc
                diff_str = f"{diff:+.2f}%"
                print(f"{model_name:<30} {our_acc:<12.2f}% {paper_acc:<12.2f}% {diff_str:<10}")
    
    print(f"\n🎯 All IJERCSE implementations completed!")
    print(f"Individual results are saved in the 'results/' directory")
    print(f"Model checkpoints are saved in the 'models/' directory")
    print(f"TensorBoard logs are in the 'lightning_logs/' directory")
    
    return 0 if len(successful_runs) == len(baselines) else 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)