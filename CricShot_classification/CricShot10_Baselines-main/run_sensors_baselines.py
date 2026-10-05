#!/usr/bin/env python3
"""
Unified runner for all Sensors CricShotClassify paper baseline models

This script implements the complete methodology from:
"CricShotClassify: An Approach to Classifying Batting Shots from Cricket Videos 
Using a Convolutional Neural Network and Gated Recurrent Unit"
Sensors 2021, 21, 2846

Expected results based on paper:
- Custom CNN-GRU: ~82% accuracy
- Dilated CNN-GRU: ~83% accuracy  
- VGG16 (frozen) + GRU: ~86% accuracy
- VGG16 (final 4 layers) + GRU: ~93% accuracy
- VGG16 (final 8 layers) + GRU: ~93% accuracy
"""

import argparse
import sys
import time
from datetime import datetime
import json
import torch

# Import all baseline models
from sensors_custom_cnn_gru import main as train_custom_cnn_gru
from sensors_dilated_cnn_gru import main as train_dilated_cnn_gru
from sensors_vgg16_gru import train_vgg16_frozen, train_vgg16_final4, train_vgg16_final8

def run_all_baselines():
    """
    Run all Sensors CricShotClassify baselines and compare results
    """
    print("="*80)
    print("SENSORS CRICSHOTCLASSIFY BASELINES")
    print("Reproducing results from Sensors 2021, 21, 2846")
    print("="*80)
    
    start_time = time.time()
    all_results = {}
    
    # 1. Custom CNN-GRU (Target: ~82%)
    print(f"\n{datetime.now()} - Starting Custom CNN-GRU baseline...")
    try:
        result = train_custom_cnn_gru()
        all_results['Custom CNN-GRU'] = result
        accuracy = result['results']['accuracy']
        print(f"✓ Custom CNN-GRU completed: {accuracy:.4f} ({accuracy*100:.2f}%)")
    except Exception as e:
        print(f"✗ Custom CNN-GRU failed: {e}")
        all_results['Custom CNN-GRU'] = {'error': str(e)}
    
    # 2. Dilated CNN-GRU (Target: ~83%)
    print(f"\n{datetime.now()} - Starting Dilated CNN-GRU baseline...")
    try:
        result = train_dilated_cnn_gru()
        all_results['Dilated CNN-GRU'] = result
        accuracy = result['results']['accuracy']
        print(f"✓ Dilated CNN-GRU completed: {accuracy:.4f} ({accuracy*100:.2f}%)")
    except Exception as e:
        print(f"✗ Dilated CNN-GRU failed: {e}")
        all_results['Dilated CNN-GRU'] = {'error': str(e)}
    
    # 3. VGG16 Frozen + GRU (Target: ~86%)
    print(f"\n{datetime.now()} - Starting VGG16 (Frozen) + GRU baseline...")
    try:
        result = train_vgg16_frozen()
        all_results['VGG16 Frozen GRU'] = result
        accuracy = result['results']['accuracy']
        print(f"✓ VGG16 Frozen GRU completed: {accuracy:.4f} ({accuracy*100:.2f}%)")
    except Exception as e:
        print(f"✗ VGG16 Frozen GRU failed: {e}")
        all_results['VGG16 Frozen GRU'] = {'error': str(e)}
    
    # 4. VGG16 Final 4 + GRU (Target: ~93%)
    print(f"\n{datetime.now()} - Starting VGG16 (Final 4) + GRU baseline...")
    try:
        result = train_vgg16_final4()
        all_results['VGG16 Final4 GRU'] = result
        accuracy = result['results']['accuracy']
        print(f"✓ VGG16 Final4 GRU completed: {accuracy:.4f} ({accuracy*100:.2f}%)")
    except Exception as e:
        print(f"✗ VGG16 Final4 GRU failed: {e}")
        all_results['VGG16 Final4 GRU'] = {'error': str(e)}
    
    # 5. VGG16 Final 8 + GRU (Target: ~93%)
    print(f"\n{datetime.now()} - Starting VGG16 (Final 8) + GRU baseline...")
    try:
        result = train_vgg16_final8()
        all_results['VGG16 Final8 GRU'] = result
        accuracy = result['results']['accuracy']
        print(f"✓ VGG16 Final8 GRU completed: {accuracy:.4f} ({accuracy*100:.2f}%)")
    except Exception as e:
        print(f"✗ VGG16 Final8 GRU failed: {e}")
        all_results['VGG16 Final8 GRU'] = {'error': str(e)}
    
    end_time = time.time()
    
    # Generate comprehensive summary
    print_comprehensive_summary(all_results, end_time - start_time)
    
    # Save consolidated results
    save_consolidated_results(all_results)
    
    return all_results

def print_comprehensive_summary(results, total_time):
    """
    Print comprehensive summary comparing all baselines with paper results
    """
    print("\n" + "="*100)
    print("SENSORS CRICSHOTCLASSIFY BASELINES - COMPREHENSIVE SUMMARY")
    print("="*100)
    
    # Expected results from paper
    paper_results = {
        'Custom CNN-GRU': 0.82,
        'Dilated CNN-GRU': 0.83,
        'VGG16 Frozen GRU': 0.86,
        'VGG16 Final4 GRU': 0.93,
        'VGG16 Final8 GRU': 0.93
    }
    
    print(f"{'Model':<25} {'Paper Target':<15} {'Achieved':<15} {'Difference':<15} {'Status':<10}")
    print("-" * 100)
    
    successful_results = []
    
    for model_name, result in results.items():
        if 'error' in result:
            print(f"{model_name:<25} {paper_results.get(model_name, 'N/A'):<15} {'ERROR':<15} {'N/A':<15} {'FAILED':<10}")
        else:
            achieved = result['results']['accuracy']
            target = paper_results.get(model_name, 0.0)
            difference = achieved - target
            status = "✓ GOOD" if difference >= -0.05 else "⚠ LOW"
            
            print(f"{model_name:<25} {target:<15.4f} {achieved:<15.4f} {difference:+.4f}{'':8} {status:<10}")
            successful_results.append((model_name, achieved, result))
    
    print("-" * 100)
    
    if successful_results:
        # Find best model
        best_model, best_acc, best_result = max(successful_results, key=lambda x: x[1])
        print(f"\nBEST PERFORMING MODEL: {best_model}")
        print(f"Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
        
        # Print detailed metrics for best model
        metrics = best_result['results']
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
    
    print(f"\nTotal execution time: {total_time/3600:.2f} hours ({total_time/60:.1f} minutes)")
    print("="*100)

def save_consolidated_results(results):
    """
    Save consolidated results from all baselines
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"results/sensors_cricshotclassify_consolidated_{timestamp}.json"
    
    # Prepare data for JSON serialization
    json_results = {}
    for model_name, result in results.items():
        if 'error' not in result:
            json_results[model_name] = {
                'accuracy': result['results']['accuracy'],
                'precision': result['results']['precision'],
                'recall': result['results']['recall'],
                'f1_score': result['results']['f1_score'],
                'model_path': result['model_path'],
                'results_file': result['results_file']
            }
        else:
            json_results[model_name] = {'error': result['error']}
    
    # Add metadata
    json_results['_metadata'] = {
        'paper': 'CricShotClassify: An Approach to Classifying Batting Shots from Cricket Videos Using CNN and GRU',
        'journal': 'Sensors 2021, 21, 2846',
        'implementation_date': datetime.now().isoformat(),
        'framework': 'PyTorch Lightning',
        'dataset': 'CricShot10 (10 classes)',
        'seed': 27
    }
    
    with open(filename, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\n📊 Consolidated results saved to: {filename}")
    return filename

def run_single_baseline(baseline_name):
    """
    Run a single baseline by name
    """
    baseline_map = {
        'custom-cnn-gru': train_custom_cnn_gru,
        'dilated-cnn-gru': train_dilated_cnn_gru,
        'vgg16-frozen': train_vgg16_frozen,
        'vgg16-final4': train_vgg16_final4,
        'vgg16-final8': train_vgg16_final8
    }
    
    if baseline_name not in baseline_map:
        print(f"❌ Unknown baseline: {baseline_name}")
        print(f"Available baselines: {list(baseline_map.keys())}")
        return None
    
    print(f"🚀 Running single baseline: {baseline_name}")
    return baseline_map[baseline_name]()

def main():
    """
    Main function with command line argument parsing
    """
    parser = argparse.ArgumentParser(
        description='Run Sensors CricShotClassify paper baselines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_sensors_baselines.py                    # Run all baselines
  python run_sensors_baselines.py --single custom-cnn-gru    # Run single baseline
  python run_sensors_baselines.py --list             # List available baselines

Available single baselines:
  custom-cnn-gru    : Custom CNN + GRU (Target: ~82%)
  dilated-cnn-gru   : Dilated CNN + GRU (Target: ~83%)
  vgg16-frozen      : VGG16 (frozen) + GRU (Target: ~86%)
  vgg16-final4      : VGG16 (final 4 layers) + GRU (Target: ~93%)
  vgg16-final8      : VGG16 (final 8 layers) + GRU (Target: ~93%)
        """
    )
    
    parser.add_argument(
        '--single', 
        type=str, 
        help='Run single baseline by name'
    )
    
    parser.add_argument(
        '--list', 
        action='store_true',
        help='List available baselines'
    )
    
    args = parser.parse_args()
    
    if args.list:
        print("Available Sensors CricShotClassify baselines:")
        print("  custom-cnn-gru    : Custom CNN + GRU (Target: ~82%)")
        print("  dilated-cnn-gru   : Dilated CNN + GRU (Target: ~83%)")
        print("  vgg16-frozen      : VGG16 (frozen) + GRU (Target: ~86%)")
        print("  vgg16-final4      : VGG16 (final 4 layers) + GRU (Target: ~93%)")
        print("  vgg16-final8      : VGG16 (final 8 layers) + GRU (Target: ~93%)")
        return
    
    if args.single:
        result = run_single_baseline(args.single)
        if result:
            print(f"\n✅ Single baseline '{args.single}' completed!")
            accuracy = result['results']['accuracy']
            print(f"Final accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    else:
        # Run all baselines
        results = run_all_baselines()
        print(f"\n🎉 All Sensors CricShotClassify baselines completed!")
        
        # Print final summary
        successful = sum(1 for r in results.values() if 'error' not in r)
        total = len(results)
        print(f"Successfully completed: {successful}/{total} baselines")

if __name__ == "__main__":
    main()