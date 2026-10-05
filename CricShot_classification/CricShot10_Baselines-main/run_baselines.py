#!/usr/bin/env python3
"""
Unified script to run 13 baseline models for comprehensive cricket shot classification evaluation:
- IJERCSE 3 models (CNN+RNN, Attention, ViT)
- Cricket-Shot 3 models (EfficientNet-B0, B4, V2-B0) 
- Balaji 1 model (LRCN)
- Our SOTA 1 model
- Sensors 3 models (Custom CNN-GRU, Dilated CNN-GRU, VGG16-GRU)
- Added 2 models (ViViT, DINOv3)
"""

import os
import sys
import torch
import subprocess
import argparse
from pathlib import Path
from common.evaluation_utils import compare_baselines, save_results
from common.seeding import set_seeds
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
    print(f"RUNNING {model_name.upper()} BASELINE")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([sys.executable, script_path], 
                              cwd=Path(__file__).parent, 
                              capture_output=False,
                              text=True)
        
        if result.returncode == 0:
            print(f"\n✅ {model_name} baseline completed successfully")
            # Find the latest results file
            results_dir = Path("results")
            if results_dir.exists():
                # Create search pattern based on model name - updated for current framework
                if "balaji" in model_name.lower() or "lrcn" in model_name.lower():
                    pattern = "lrcn_balaji*"
                elif "sota" in model_name.lower():
                    pattern = "improved_sota*"
                elif "cricket-shot" in model_name.lower() and "b0" in model_name.lower():
                    pattern = "cricket_shot_b0*"
                elif "cricket-shot" in model_name.lower() and "b4" in model_name.lower():
                    pattern = "cricket_shot_b4*"
                elif "cricket-shot" in model_name.lower() and "v2b0" in model_name.lower():
                    pattern = "cricket_shot_v2b0*"
                elif "added" in model_name.lower() or "baselines" in model_name.lower():
                    # For added_baselines.py script, look for both ViViT and DINOv3 results
                    pattern = "*vivit_baseline*" if "vivit" in model_name.lower() else "*dinov3_baseline*"
                else:
                    # Generic pattern matching
                    clean_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
                    pattern = f"*{clean_name}*"
                
                results_files = list(results_dir.glob(pattern))
                latest_file = max(results_files, key=lambda x: x.stat().st_mtime) if results_files else None
                return result.returncode, str(latest_file) if latest_file else None
            else:
                return result.returncode, None
        else:
            print(f"\n❌ {model_name} baseline failed with return code: {result.returncode}")
            return result.returncode, None
        
    except Exception as e:
        print(f"\n❌ Error running {model_name} baseline: {str(e)}")
        return 1, None

def main():
    """
    Main function to run all 13 baseline models for comprehensive evaluation
    """
    parser = argparse.ArgumentParser(
        description='Run 13 Cricket Shot Classification Baselines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script runs all 13 models:
  - IJERCSE 3 models: CNN+RNN, Attention Networks, Vision Transformer
  - Cricket-Shot 3 models: EfficientNet-B0, B4, V2-B0 + GRU
  - Balaji 1 model: LRCN (CNN+LSTM)
  - Our SOTA 1 model: Improved architecture
  - Sensors 3 models: Custom CNN-GRU, Dilated CNN-GRU, VGG16-GRU
  - Added 2 models: ViViT, DINOv3

Examples:
  python run_baselines.py                    # Run all 13 models
  python run_baselines.py --dry-run          # Show what would be run
  python run_baselines.py --skip-comparison  # Skip final comparison
        """
    )
    
    parser.add_argument(
        '--skip-comparison',
        action='store_true', 
        help='Skip the final baseline comparison'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be run without actually running'
    )
    
    args = parser.parse_args()
    
    print("🚀 Starting Comprehensive Cricket Shot Classification Evaluation")
    print("📊 Running 13 baseline models for complete comparison")
    print("   - IJERCSE: 3 models | Cricket-Shot: 3 models | Balaji: 1 model")
    print("   - Our SOTA: 1 model | Sensors: 3 models | Added: 2 models | Total: 13 models")
    
    # Set seeds for reproducibility
    set_seeds()
    print(f"🎲 Using fixed seed: 27 for reproducible results")
    print(f"📁 Dataset: /home/st/common_dataset/CricShot10")
    
    if args.dry_run:
        print("🧪 DRY RUN MODE - No scripts will be executed")
    
    # Define individual baselines (6 scripts, 7 models)
    individual_baselines = [
        {
            'script': 'balaji_baseline_lightning.py',
            'name': 'Balaji LRCN',
            'description': 'CNN + LSTM architecture (1/13)',
            'category': 'Balaji'
        },
        {
            'script': 'sota_ours.py',
            'name': 'Our SOTA',
            'description': 'Improved architecture with better video handling (2/13)',
            'category': 'SOTA'
        },
        {
            'script': 'cricket_shot_b0_baseline.py',
            'name': 'Cricket-Shot B0',
            'description': 'EfficientNet-B0 + GRU (3/13)',
            'category': 'Cricket-Shot'
        },
        {
            'script': 'cricket_shot_b4_baseline.py',
            'name': 'Cricket-Shot B4',
            'description': 'EfficientNet-B4 + GRU (4/13)',
            'category': 'Cricket-Shot'
        },
        {
            'script': 'cricket_shot_v2b0_baseline.py',
            'name': 'Cricket-Shot V2-B0',
            'description': 'EfficientNet-V2-B0 + GRU (5/13)',
            'category': 'Cricket-Shot'
        },
        {
            'script': 'added_baselines.py',
            'name': 'Added Baselines',
            'description': 'ViViT and DINOv3 models with SOTA preprocessing (6-7/13)',
            'category': 'Added'
        }
    ]
    
    # Specialized runners (6 models total: 3 IJERCSE + 3 Sensors)
    specialized_runners = [
        {
            'script': 'run_ijercse_baselines.py',
            'name': 'IJERCSE Models',
            'description': 'IJERCSE 3 models: CNN+RNN, Attention Networks, Vision Transformer (8-10/13)',
            'category': 'IJERCSE',
            'model_count': 3,
            'handles_multiple': True
        },
        {
            'script': 'run_sensors_baselines.py',
            'name': 'Sensors Models',
            'description': 'Sensors 3 models: Custom CNN-GRU, Dilated CNN-GRU, VGG16-GRU (11-13/13)',
            'category': 'Sensors',
            'model_count': 3,
            'handles_multiple': True
        }
    ]
    
    results = []
    successful_runs = []
    result_files = []
    
    # Run individual baselines (6 scripts, 7/13 models)
    print(f"\n📋 PHASE 1: Running Individual Baselines ({len(individual_baselines)} scripts, 7/13 models)")
    print("="*70)
    
    if args.dry_run:
        print("🧪 DRY RUN - Individual baselines that would be executed:")
        for baseline in individual_baselines:
            status = "✅" if os.path.exists(baseline['script']) else "❌"
            print(f"  {status} {baseline['name']} - {baseline['description']}")
    else:
        for i, baseline in enumerate(individual_baselines, 1):
            script_path = baseline['script']
            model_name = baseline['name']
            
            print(f"\n🔍 Running Model {i}/{len(individual_baselines)}: {model_name}")
            print(f"   📝 {baseline['description']}")
            print(f"   📄 Script: {script_path}")
            
            # Check if script exists
            if not os.path.exists(script_path):
                print(f"❌ Script not found: {script_path}")
                continue
                
            # Run the baseline
            return_code, results_file = run_baseline_script(script_path, model_name)
            
            if return_code == 0:
                # Special handling for added_baselines.py which generates multiple results
                if script_path == 'added_baselines.py':
                    # Look for both ViViT and DINOv3 results
                    results_dir = Path("results")
                    if results_dir.exists():
                        # Look for ViViT results
                        vivit_patterns = list(results_dir.glob("vivit_baseline*"))
                        if vivit_patterns:
                            latest_vivit = max(vivit_patterns, key=lambda x: x.stat().st_mtime)
                            successful_runs.append("ViViT Baseline")
                            try:
                                with open(latest_vivit, 'r') as f:
                                    vivit_data = json.load(f)
                                    results.append(vivit_data)
                                    result_files.append(str(latest_vivit))
                                    print(f"  ✅ ViViT Baseline results collected")
                            except Exception as e:
                                print(f"  ⚠️  Could not read ViViT results: {e}")
                        
                        # Look for DINOv3 results
                        dinov3_patterns = list(results_dir.glob("dinov3_baseline*"))
                        if dinov3_patterns:
                            latest_dinov3 = max(dinov3_patterns, key=lambda x: x.stat().st_mtime)
                            successful_runs.append("DINOv3 Baseline")
                            try:
                                with open(latest_dinov3, 'r') as f:
                                    dinov3_data = json.load(f)
                                    results.append(dinov3_data)
                                    result_files.append(str(latest_dinov3))
                                    print(f"  ✅ DINOv3 Baseline results collected")
                            except Exception as e:
                                print(f"  ⚠️  Could not read DINOv3 results: {e}")
                    
                    print(f"✅ {model_name} completed - Multiple results collected")
                else:
                    # Standard single-model handling
                    successful_runs.append(model_name)
                    if results_file and os.path.exists(results_file):
                        with open(results_file, 'r') as f:
                            result_data = json.load(f)
                            results.append(result_data)
                            result_files.append(results_file)
                            print(f"✅ {model_name} completed - Results saved")
            else:
                print(f"⚠️  {model_name} baseline failed, skipping from comparison")
    
    # Run specialized runners (6/13 models: 3 IJERCSE + 3 Sensors)
    total_specialized_models = sum(runner['model_count'] for runner in specialized_runners)
    print(f"\n📋 PHASE 2: Running Specialized Baseline Runners ({total_specialized_models}/13 models)")
    print("="*70)
    
    if args.dry_run:
        print("🧪 DRY RUN - Specialized runners that would be executed:")
        for runner in specialized_runners:
            status = "✅" if os.path.exists(runner['script']) else "❌"
            print(f"  {status} {runner['name']} - {runner['description']}")
    else:
        for runner_idx, runner in enumerate(specialized_runners, 1):
            script_path = runner['script']
            runner_name = runner['name']
            
            print(f"\n🔍 Running Runner {runner_idx}/{len(specialized_runners)}: {runner_name}")
            print(f"   📝 {runner['description']}")
            print(f"   📄 Script: {script_path}")
            print(f"   🎯 Expected {runner['model_count']} models")
            
            # Check if script exists
            if not os.path.exists(script_path):
                print(f"❌ Script not found: {script_path}")
                continue
                
            # Run the specialized runner
            return_code, results_file = run_baseline_script(script_path, runner_name)
            
            if return_code == 0:
                print(f"✅ {runner_name} runner completed successfully")
                models_found = 0
                
                # For specialized runners, collect all result files they may have created
                results_dir = Path("results")
                if results_dir.exists():
                    # Look for result files created during this run based on runner type
                    if 'ijercse' in runner_name.lower():
                        # Look for IJERCSE result files (3 models)
                        ijercse_patterns = [
                            ("ijercse_cnn_rnn*", "IJERCSE CNN-RNN"),
                            ("ijercse_attention_networks*", "IJERCSE Attention"),
                            ("ijercse_vision_transformer*", "IJERCSE ViT")
                        ]
                        for pattern, display_name in ijercse_patterns:
                            pattern_results = list(results_dir.glob(pattern))
                            if pattern_results:
                                latest_file = max(pattern_results, key=lambda x: x.stat().st_mtime)
                                successful_runs.append(display_name)
                                models_found += 1
                                try:
                                    with open(latest_file, 'r') as f:
                                        result_data = json.load(f)
                                        results.append(result_data)
                                        result_files.append(str(latest_file))
                                        print(f"  ✅ {display_name} results collected")
                                except Exception as e:
                                    print(f"  ⚠️  Could not read {display_name} results from {latest_file}: {e}")
                                    
                    elif 'sensors' in runner_name.lower():
                        # Look for Sensors result files (3 models)
                        sensors_patterns = [
                            ("sensors_custom_cnn_gru*", "Sensors Custom CNN-GRU"),
                            ("sensors_dilated_cnn_gru*", "Sensors Dilated CNN-GRU"),
                            ("sensors_vgg16_gru*", "Sensors VGG16-GRU")
                        ]
                        for pattern, display_name in sensors_patterns:
                            pattern_results = list(results_dir.glob(pattern))
                            if pattern_results:
                                latest_file = max(pattern_results, key=lambda x: x.stat().st_mtime)
                                successful_runs.append(display_name)
                                models_found += 1
                                try:
                                    with open(latest_file, 'r') as f:
                                        result_data = json.load(f)
                                        results.append(result_data)
                                        result_files.append(str(latest_file))
                                        print(f"  ✅ {display_name} results collected")
                                except Exception as e:
                                    print(f"  ⚠️  Could not read {display_name} results from {latest_file}: {e}")
                
                print(f"   📊 Collected results from {models_found}/{runner['model_count']} models")
            else:
                print(f"⚠️  {runner_name} failed, skipping from comparison")
    
    print(f"\n📊 COMPREHENSIVE EVALUATION SUMMARY")
    print(f"{'='*70}")
    expected_total_models = 7 + total_specialized_models  # 7 individual models (including 2 from added_baselines.py)
    print(f"🎯 Target: {expected_total_models} models (7 individual + 6 specialized)")
    print(f"✅ Completed: {len(successful_runs)} models")
    print(f"📈 Success Rate: {len(successful_runs)}/{expected_total_models} ({len(successful_runs)/expected_total_models*100:.1f}%)")
    
    if successful_runs:
        print(f"\n📋 COMPLETED MODELS BY CATEGORY:")
        
        # Group by category
        categories = {
            'Balaji': [],
            'SOTA': [], 
            'Cricket-Shot': [],
            'IJERCSE': [],
            'Sensors': [],
            'Added': []
        }
        
        for model_name in successful_runs:
            if 'Balaji' in model_name:
                categories['Balaji'].append(model_name)
            elif 'SOTA' in model_name:
                categories['SOTA'].append(model_name)
            elif 'Cricket-Shot' in model_name:
                categories['Cricket-Shot'].append(model_name)
            elif 'IJERCSE' in model_name:
                categories['IJERCSE'].append(model_name)
            elif 'Sensors' in model_name:
                categories['Sensors'].append(model_name)
            elif 'ViViT' in model_name or 'DINOv3' in model_name or 'Added' in model_name:
                categories['Added'].append(model_name)
        
        for category, models in categories.items():
            if models:
                print(f"\n  🔹 {category} ({len(models)} models):")
                for model in models:
                    print(f"    ✅ {model}")
        
        # Show any missing models
        missing_count = expected_total_models - len(successful_runs)
        if missing_count > 0:
            print(f"\n⚠️  {missing_count} models may have failed - check individual outputs above")
    else:
        print(f"\n❌ No models completed successfully")
    
    # Compare baselines if we have results from multiple models (unless --skip-comparison)
    if not args.skip_comparison and not args.dry_run:
        if len(results) > 1:
            print(f"\n📈 COMPREHENSIVE MODEL COMPARISON")
            print("="*70)
            print(f"Comparing results from {len(results)} models:")
            compare_baselines(results, successful_runs)
        elif len(results) == 1:
            print(f"\n📈 SINGLE MODEL RESULTS")
            print("="*70)
            print(f"Only one model completed successfully: {successful_runs[0]}")
            result = results[0]
            print(f"🎯 Accuracy: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
            print(f"🎯 Precision: {result['precision']:.4f}")
            print(f"🎯 Recall: {result['recall']:.4f}")
            print(f"🎯 F1-Score: {result['f1_score']:.4f}")
        else:
            print(f"\n⚠️  No model results available for comparison")
    elif args.skip_comparison:
        print(f"\n⏭️  Comparison skipped (--skip-comparison specified)")
    elif args.dry_run:
        print(f"\n🧪 DRY RUN - Comparison would be performed if results were available")
    
    print(f"\n🎯 COMPREHENSIVE BASELINE EVALUATION COMPLETED!")
    print(f"=" * 70)
    print(f"📂 Individual results saved in: 'results/' directory")
    print(f"💾 Model checkpoints saved in: 'models/' directory") 
    print(f"📊 TensorBoard logs saved in: 'lightning_logs/' directory")
    print(f"🏆 Final tally: {len(successful_runs)}/{expected_total_models} models completed successfully")
    
    # Return success if we got most models (allow for some failures)
    success_threshold = 0.7  # At least 70% of models should succeed
    return 0 if len(successful_runs) >= (expected_total_models * success_threshold) else 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)