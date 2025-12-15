"""
Step 2.5: Model Comparison & Selection
=======================================
Compare all 4 trained models and select the best one

Comparison Metrics:
- Accuracy, Precision, Recall, F1-Score
- Top-5 Accuracy
- Inference Speed (FPS)
- Model Size
- Per-class performance
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time
import warnings
warnings.filterwarnings('ignore')

print("Installing required packages...")
os.system("pip install -q tensorflow pillow")

import tensorflow as tf
from tensorflow import keras

# ============================================================================
# CONFIGURATION
# ============================================================================

MODELS_DIR = Path("models")
BASE_DIR = Path("coco_prepared_dataset")
CLASSIFICATION_DIR = BASE_DIR / "classification"
COMPARISON_DIR = Path("model_comparison")

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = ['vgg16', 'resnet50', 'mobilenetv2', 'efficientnetb0']
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ============================================================================
# LOAD MODELS AND METRICS
# ============================================================================

def load_all_metrics():
    """Load test metrics from all models"""
    print("\n📊 Loading metrics from all models...")
    
    all_metrics = {}
    
    for model_name in MODEL_NAMES:
        model_dir = MODELS_DIR / model_name
        metrics_file = model_dir / 'test_metrics.json'
        
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                all_metrics[model_name] = json.load(f)
            print(f"✅ Loaded {model_name} metrics")
        else:
            print(f"⚠️  {model_name} metrics not found")
    
    return all_metrics

def load_all_models():
    """Load all trained models"""
    print("\n🔄 Loading all models...")
    
    models = {}
    
    for model_name in MODEL_NAMES:
        model_path = MODELS_DIR / model_name / 'best_model.h5'
        
        if model_path.exists():
            try:
                models[model_name] = keras.models.load_model(model_path)
                print(f"✅ Loaded {model_name}")
            except Exception as e:
                print(f"❌ Error loading {model_name}: {e}")
        else:
            print(f"⚠️  {model_name} model file not found")
    
    return models

# ============================================================================
# INFERENCE SPEED BENCHMARK
# ============================================================================

def benchmark_inference_speed(models, num_samples=100):
    """Benchmark inference speed for all models"""
    print(f"\n⏱️  Benchmarking inference speed ({num_samples} samples)...")
    
    # Create dummy input
    dummy_input = np.random.rand(1, IMG_SIZE[0], IMG_SIZE[1], 3).astype(np.float32)
    
    speed_results = {}
    
    for model_name, model in models.items():
        print(f"\n  Testing {model_name}...")
        
        # Warmup
        for _ in range(10):
            _ = model.predict(dummy_input, verbose=0)
        
        # Measure
        times = []
        for _ in range(num_samples):
            start = time.time()
            _ = model.predict(dummy_input, verbose=0)
            end = time.time()
            times.append((end - start) * 1000)  # Convert to ms
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        fps = 1000 / avg_time
        
        speed_results[model_name] = {
            'avg_time_ms': avg_time,
            'std_time_ms': std_time,
            'fps': fps
        }
        
        print(f"    Avg: {avg_time:.2f} ms ± {std_time:.2f} ms ({fps:.1f} FPS)")
    
    return speed_results

# ============================================================================
# MODEL SIZE ANALYSIS
# ============================================================================

def get_model_sizes():
    """Get model file sizes"""
    print("\n📦 Analyzing model sizes...")
    
    size_results = {}
    
    for model_name in MODEL_NAMES:
        model_dir = MODELS_DIR / model_name
        h5_file = model_dir / 'best_model.h5'
        
        if h5_file.exists():
            size_mb = os.path.getsize(h5_file) / (1024 * 1024)
            size_results[model_name] = size_mb
            print(f"  {model_name}: {size_mb:.2f} MB")
    
    return size_results

# ============================================================================
# COMPARISON VISUALIZATIONS
# ============================================================================

def plot_accuracy_comparison(metrics):
    """Compare accuracy metrics"""
    print("\n📊 Creating accuracy comparison...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Model Accuracy Comparison', fontsize=16, fontweight='bold')
    
    models = list(metrics.keys())
    
    # 1. Test Accuracy
    ax1 = axes[0, 0]
    accuracies = [metrics[m]['test_accuracy'] * 100 for m in models]
    bars = ax1.bar(models, accuracies, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.7)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Test Accuracy', fontsize=12, fontweight='bold')
    ax1.set_ylim([min(accuracies) - 5, 100])
    ax1.grid(axis='y', alpha=0.3)
    
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        ax1.text(i, acc + 1, f'{acc:.2f}%', ha='center', fontweight='bold')
    
    # 2. Top-5 Accuracy
    ax2 = axes[0, 1]
    top5_acc = [metrics[m]['test_top5_accuracy'] * 100 for m in models]
    bars = ax2.bar(models, top5_acc, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.7)
    ax2.set_ylabel('Top-5 Accuracy (%)', fontsize=11)
    ax2.set_title('Top-5 Accuracy', fontsize=12, fontweight='bold')
    ax2.set_ylim([min(top5_acc) - 5, 100])
    ax2.grid(axis='y', alpha=0.3)
    
    for i, (bar, acc) in enumerate(zip(bars, top5_acc)):
        ax2.text(i, acc + 1, f'{acc:.2f}%', ha='center', fontweight='bold')
    
    # 3. Precision & Recall
    ax3 = axes[1, 0]
    x = np.arange(len(models))
    width = 0.35
    
    precisions = [metrics[m]['classification_report']['macro avg']['precision'] for m in models]
    recalls = [metrics[m]['classification_report']['macro avg']['recall'] for m in models]
    
    ax3.bar(x - width/2, precisions, width, label='Precision', alpha=0.8)
    ax3.bar(x + width/2, recalls, width, label='Recall', alpha=0.8)
    ax3.set_ylabel('Score', fontsize=11)
    ax3.set_title('Precision & Recall', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(models)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. F1-Score
    ax4 = axes[1, 1]
    f1_scores = [metrics[m]['classification_report']['macro avg']['f1-score'] for m in models]
    bars = ax4.bar(models, f1_scores, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.7)
    ax4.set_ylabel('F1-Score', fontsize=11)
    ax4.set_title('Macro F1-Score', fontsize=12, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    for i, (bar, f1) in enumerate(zip(bars, f1_scores)):
        ax4.text(i, f1 + 0.02, f'{f1:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(COMPARISON_DIR / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: accuracy_comparison.png")
    plt.show()

def plot_speed_size_comparison(speed_results, size_results):
    """Compare speed and size"""
    print("\n📊 Creating speed & size comparison...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Model Efficiency Comparison', fontsize=16, fontweight='bold')
    
    models = list(speed_results.keys())
    
    # 1. Inference Time
    ax1 = axes[0]
    times = [speed_results[m]['avg_time_ms'] for m in models]
    bars = ax1.barh(models, times, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.7)
    ax1.set_xlabel('Inference Time (ms)', fontsize=11)
    ax1.set_title('Average Inference Time', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    for i, (bar, time_val) in enumerate(zip(bars, times)):
        ax1.text(time_val + 5, i, f'{time_val:.1f} ms', va='center', fontweight='bold')
    
    # 2. FPS
    ax2 = axes[1]
    fps_values = [speed_results[m]['fps'] for m in models]
    bars = ax2.barh(models, fps_values, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.7)
    ax2.set_xlabel('Frames Per Second', fontsize=11)
    ax2.set_title('Throughput (FPS)', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    for i, (bar, fps) in enumerate(zip(bars, fps_values)):
        ax2.text(fps + 1, i, f'{fps:.1f} FPS', va='center', fontweight='bold')
    
    # 3. Model Size
    ax3 = axes[2]
    sizes = [size_results[m] for m in models]
    bars = ax3.barh(models, sizes, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.7)
    ax3.set_xlabel('Model Size (MB)', fontsize=11)
    ax3.set_title('Model File Size', fontsize=12, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    
    for i, (bar, size) in enumerate(zip(bars, sizes)):
        ax3.text(size + 5, i, f'{size:.1f} MB', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(COMPARISON_DIR / 'efficiency_comparison.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: efficiency_comparison.png")
    plt.show()

def plot_radar_comparison(metrics, speed_results, size_results):
    """Create radar chart for overall comparison"""
    print("\n📊 Creating radar comparison...")
    
    models = list(metrics.keys())
    
    # Normalize metrics to 0-1 scale
    accuracies = np.array([metrics[m]['test_accuracy'] for m in models])
    top5_accs = np.array([metrics[m]['test_top5_accuracy'] for m in models])
    f1_scores = np.array([metrics[m]['classification_report']['macro avg']['f1-score'] for m in models])
    
    # Speed (higher is better, normalize inversely)
    speeds = np.array([speed_results[m]['fps'] for m in models])
    speeds_norm = speeds / speeds.max()
    
    # Size (smaller is better, normalize inversely)
    sizes = np.array([size_results[m] for m in models])
    sizes_norm = 1 - (sizes / sizes.max())
    
    # Create radar chart
    categories = ['Accuracy', 'Top-5 Acc', 'F1-Score', 'Speed (FPS)', 'Compact (1/size)']
    N = len(categories)
    
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
    
    for i, model in enumerate(models):
        values = [
            accuracies[i],
            top5_accs[i],
            f1_scores[i],
            speeds_norm[i],
            sizes_norm[i]
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model.upper(), color=colors[i])
        ax.fill(angles, values, alpha=0.15, color=colors[i])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
    ax.grid(True)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.title('Overall Model Comparison (Normalized)', size=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(COMPARISON_DIR / 'radar_comparison.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: radar_comparison.png")
    plt.show()

def create_comparison_table(metrics, speed_results, size_results):
    """Create detailed comparison table"""
    print("\n📊 Creating comparison table...")
    
    models = list(metrics.keys())
    
    comparison_data = []
    
    for model in models:
        row = {
            'Model': model.upper(),
            'Test Accuracy (%)': f"{metrics[model]['test_accuracy']*100:.2f}",
            'Top-5 Accuracy (%)': f"{metrics[model]['test_top5_accuracy']*100:.2f}",
            'Precision': f"{metrics[model]['classification_report']['macro avg']['precision']:.4f}",
            'Recall': f"{metrics[model]['classification_report']['macro avg']['recall']:.4f}",
            'F1-Score': f"{metrics[model]['classification_report']['macro avg']['f1-score']:.4f}",
            'Inference Time (ms)': f"{speed_results[model]['avg_time_ms']:.2f}",
            'FPS': f"{speed_results[model]['fps']:.1f}",
            'Model Size (MB)': f"{size_results[model]:.2f}"
        }
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    
    # Create table visualization
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=df.values, colLabels=df.columns,
                     cellLoc='center', loc='center',
                     colWidths=[0.12]*len(df.columns))
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color rows
    colors = ['#ecf0f1', '#ffffff']
    for i in range(1, len(df) + 1):
        for j in range(len(df.columns)):
            table[(i, j)].set_facecolor(colors[i % 2])
    
    plt.title('Detailed Model Comparison', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(COMPARISON_DIR / 'comparison_table.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: comparison_table.png")
    plt.show()
    
    # Save CSV
    df.to_csv(COMPARISON_DIR / 'comparison_table.csv', index=False)
    print("✅ Saved: comparison_table.csv")
    
    return df

# ============================================================================
# RECOMMENDATION SYSTEM
# ============================================================================

def recommend_best_model(metrics, speed_results, size_results):
    """Recommend best model based on criteria"""
    print("\n🎯 Analyzing models for recommendation...")
    
    models = list(metrics.keys())
    
    # Calculate scores
    scores = {}
    
    for model in models:
        accuracy_score = metrics[model]['test_accuracy']
        speed_score = speed_results[model]['fps'] / max([speed_results[m]['fps'] for m in models])
        size_score = 1 - (size_results[model] / max([size_results[m] for m in models]))
        
        # Weighted score (accuracy: 50%, speed: 30%, size: 20%)
        overall_score = (accuracy_score * 0.5) + (speed_score * 0.3) + (size_score * 0.2)
        
        scores[model] = {
            'accuracy_score': accuracy_score,
            'speed_score': speed_score,
            'size_score': size_score,
            'overall_score': overall_score
        }
    
    # Find best models
    best_overall = max(scores.items(), key=lambda x: x[1]['overall_score'])[0]
    best_accuracy = max(models, key=lambda m: metrics[m]['test_accuracy'])
    best_speed = max(models, key=lambda m: speed_results[m]['fps'])
    best_size = min(models, key=lambda m: size_results[m])
    
    return {
        'best_overall': best_overall,
        'best_accuracy': best_accuracy,
        'best_speed': best_speed,
        'best_size': best_size,
        'scores': scores
    }

# ============================================================================
# GENERATE REPORT
# ============================================================================

def generate_comparison_report(metrics, speed_results, size_results, recommendations):
    """Generate comprehensive comparison report"""
    print("\n📝 Generating comparison report...")
    
    report = f"""
╔═══════════════════════════════════════════════════════════════════════╗
║                   MODEL COMPARISON REPORT                              ║
╚═══════════════════════════════════════════════════════════════════════╝

📊 MODELS EVALUATED
{'='*75}
"""
    
    for model in metrics.keys():
        report += f"✓ {model.upper()}\n"
    
    report += f"""
{'='*75}

🎯 PERFORMANCE METRICS
{'='*75}
"""
    
    for model in metrics.keys():
        report += f"""
{model.upper()}:
  • Test Accuracy:     {metrics[model]['test_accuracy']*100:.2f}%
  • Top-5 Accuracy:    {metrics[model]['test_top5_accuracy']*100:.2f}%
  • F1-Score:          {metrics[model]['classification_report']['macro avg']['f1-score']:.4f}
  • Inference Speed:   {speed_results[model]['avg_time_ms']:.2f} ms ({speed_results[model]['fps']:.1f} FPS)
  • Model Size:        {size_results[model]:.2f} MB
"""
    
    report += f"""
{'='*75}

🏆 RECOMMENDATIONS
{'='*75}

Best Overall Model:       {recommendations['best_overall'].upper()}
  └─ Balanced accuracy, speed, and size

Best Accuracy:            {recommendations['best_accuracy'].upper()}
  └─ Highest test accuracy

Best Speed:               {recommendations['best_speed'].upper()}
  └─ Fastest inference (CPU-friendly)

Most Compact:             {recommendations['best_size'].upper()}
  └─ Smallest model size

{'='*75}

💡 DEPLOYMENT RECOMMENDATIONS
{'='*75}

For Streamlit Web App (CPU):
  ✓ Primary: {recommendations['best_overall'].upper()}
    - Good balance of accuracy and speed
    - Suitable for real-time inference
    
For Mobile Deployment:
  ✓ Primary: {recommendations['best_speed'].upper()}
    - Optimized for mobile/edge devices
    - Fast inference with acceptable accuracy
    
For Maximum Accuracy:
  ✓ Primary: {recommendations['best_accuracy'].upper()}
    - Best performance on test set
    - Use when accuracy is critical

{'='*75}

📁 OUTPUT FILES
{'='*75}
✓ accuracy_comparison.png      - Accuracy metrics visualization
✓ efficiency_comparison.png    - Speed and size comparison
✓ radar_comparison.png          - Overall normalized comparison
✓ comparison_table.png          - Detailed metrics table
✓ comparison_table.csv          - Metrics in CSV format
✓ comparison_report.txt         - This report

{'='*75}
✅ Comparison complete! Ready for Streamlit integration.
{'='*75}
"""
    
    print(report)
    
    with open(COMPARISON_DIR / 'comparison_report.txt', 'w') as f:
        f.write(report)
    
    print("✅ Report saved: comparison_report.txt")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main comparison pipeline"""
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║              MODEL COMPARISON & SELECTION                      ║")
    print("╚═══════════════════════════════════════════════════════════════╝\n")
    
    # Load metrics
    metrics = load_all_metrics()
    
    if not metrics:
        print("❌ No metrics found. Please train models first.")
        return
    
    # Load models for speed testing
    models = load_all_models()
    
    if not models:
        print("❌ No models found. Please train models first.")
        return
    
    # Benchmark speed
    speed_results = benchmark_inference_speed(models)
    
    # Get model sizes
    size_results = get_model_sizes()
    
    # Create visualizations
    plot_accuracy_comparison(metrics)
    plot_speed_size_comparison(speed_results, size_results)
    plot_radar_comparison(metrics, speed_results, size_results)
    
    # Create comparison table
    df = create_comparison_table(metrics, speed_results, size_results)
    
    # Get recommendations
    recommendations = recommend_best_model(metrics, speed_results, size_results)
    
    # Generate report
    generate_comparison_report(metrics, speed_results, size_results, recommendations)
    
    print("\n" + "="*75)
    print("🎉 MODEL COMPARISON COMPLETE!")
    print("="*75)
    print(f"\n📁 Results saved in: {COMPARISON_DIR}")
    print(f"\n🏆 Recommended model: {recommendations['best_overall'].upper()}")
    print("\n✅ Ready for Streamlit deployment!")

if __name__ == "__main__":
    main()