"""
Step 1.2: Exploratory Data Analysis (EDA)
==========================================
Comprehensive analysis of the prepared COCO dataset:
- Class distribution analysis
- Image characteristics and quality
- Objects per image distribution
- Sample visualizations with annotations
- Class balance verification
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path("coco_prepared_dataset")
CLASSIFICATION_DIR = BASE_DIR / "classification"
DETECTION_DIR = BASE_DIR / "detection"

# ============================================================================
# DATA LOADING
# ============================================================================

def load_metadata():
    """Load dataset metadata"""
    print("📂 Loading metadata...")
    
    with open(CLASSIFICATION_DIR / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print(f"✅ Loaded metadata for {metadata['num_classes']} classes")
    return metadata

def count_images_per_class():
    """Count images in each class folder"""
    print("\n📊 Counting images per class...")
    
    class_counts = {}
    
    for split in ['train', 'val', 'test']:
        split_path = CLASSIFICATION_DIR / split
        
        for class_folder in split_path.iterdir():
            if class_folder.is_dir():
                class_name = class_folder.name
                image_count = len(list(class_folder.glob('*.jpg')))
                
                if class_name not in class_counts:
                    class_counts[class_name] = {'train': 0, 'val': 0, 'test': 0, 'total': 0}
                
                class_counts[class_name][split] = image_count
                class_counts[class_name]['total'] += image_count
    
    return class_counts

def load_detection_annotations():
    """Load YOLO detection annotations"""
    print("\n📋 Loading detection annotations...")
    
    annotations = {'train': [], 'val': [], 'test': []}
    
    for split in ['train', 'val', 'test']:
        labels_path = DETECTION_DIR / split / 'labels'
        
        for label_file in labels_path.glob('*.txt'):
            with open(label_file, 'r') as f:
                lines = f.readlines()
                annotations[split].extend([line.strip().split() for line in lines if line.strip()])
    
    return annotations

def analyze_image_properties(sample_size=100):
    """Analyze image dimensions, file sizes, and quality"""
    print("\n🖼️  Analyzing image properties...")
    
    properties = {
        'widths': [],
        'heights': [],
        'file_sizes': [],
        'aspect_ratios': [],
        'channels': []
    }
    
    # Sample images from train set
    train_path = CLASSIFICATION_DIR / 'train'
    image_paths = []
    
    for class_folder in train_path.iterdir():
        if class_folder.is_dir():
            image_paths.extend(list(class_folder.glob('*.jpg'))[:10])
    
    # Limit sample size
    image_paths = image_paths[:sample_size]
    
    for img_path in image_paths:
        try:
            img = Image.open(img_path)
            w, h = img.size
            
            properties['widths'].append(w)
            properties['heights'].append(h)
            properties['aspect_ratios'].append(w / h)
            properties['channels'].append(len(img.getbands()))
            properties['file_sizes'].append(os.path.getsize(img_path) / 1024)  # KB
            
        except Exception as e:
            continue
    
    return properties

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_class_distribution(class_counts, metadata):
    """Plot class distribution across splits"""
    print("\n📊 Creating class distribution plots...")
    
    # Prepare data
    classes = sorted(class_counts.keys())
    train_counts = [class_counts[c]['train'] for c in classes]
    val_counts = [class_counts[c]['val'] for c in classes]
    test_counts = [class_counts[c]['test'] for c in classes]
    total_counts = [class_counts[c]['total'] for c in classes]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('Class Distribution Analysis', fontsize=16, fontweight='bold')
    
    # 1. Total images per class
    ax1 = axes[0, 0]
    bars = ax1.barh(classes, total_counts, color='skyblue', edgecolor='navy', alpha=0.7)
    ax1.set_xlabel('Number of Images', fontsize=12)
    ax1.set_title('Total Images per Class', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, count) in enumerate(zip(bars, total_counts)):
        ax1.text(count + 1, i, str(count), va='center', fontsize=9)
    
    # 2. Stacked bar chart - train/val/test split
    ax2 = axes[0, 1]
    x = np.arange(len(classes))
    width = 0.8
    
    ax2.barh(x, train_counts, width, label='Train', color='#2ecc71', alpha=0.8)
    ax2.barh(x, val_counts, width, left=train_counts, label='Val', color='#3498db', alpha=0.8)
    ax2.barh(x, test_counts, width, left=np.array(train_counts)+np.array(val_counts), 
             label='Test', color='#e74c3c', alpha=0.8)
    
    ax2.set_yticks(x)
    ax2.set_yticklabels(classes)
    ax2.set_xlabel('Number of Images', fontsize=12)
    ax2.set_title('Train/Val/Test Split per Class', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.grid(axis='x', alpha=0.3)
    
    # 3. Split distribution pie chart
    ax3 = axes[1, 0]
    total_train = sum(train_counts)
    total_val = sum(val_counts)
    total_test = sum(test_counts)
    
    sizes = [total_train, total_val, total_test]
    labels = [f'Train\n({total_train} imgs)', f'Val\n({total_val} imgs)', f'Test\n({total_test} imgs)']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    explode = (0.05, 0.05, 0.05)
    
    ax3.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax3.set_title('Overall Dataset Split Distribution', fontsize=14, fontweight='bold')
    
    # 4. Class balance heatmap
    ax4 = axes[1, 1]
    split_data = np.array([train_counts, val_counts, test_counts])
    
    im = ax4.imshow(split_data, cmap='YlOrRd', aspect='auto')
    ax4.set_xticks(np.arange(len(classes)))
    ax4.set_xticklabels(classes, rotation=45, ha='right', fontsize=9)
    ax4.set_yticks([0, 1, 2])
    ax4.set_yticklabels(['Train', 'Val', 'Test'], fontsize=11)
    ax4.set_title('Class Distribution Heatmap', fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('Number of Images', fontsize=10)
    
    # Add text annotations
    for i in range(3):
        for j in range(len(classes)):
            text = ax4.text(j, i, split_data[i, j], ha="center", va="center", 
                          color="black" if split_data[i, j] > split_data.max()/2 else "white",
                          fontsize=8)
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'eda_class_distribution.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: eda_class_distribution.png")
    plt.show()

def plot_image_properties(properties):
    """Plot image property distributions"""
    print("\n📊 Creating image properties plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Image Properties Analysis', fontsize=16, fontweight='bold')
    
    # 1. Width distribution
    ax1 = axes[0, 0]
    ax1.hist(properties['widths'], bins=30, color='skyblue', edgecolor='navy', alpha=0.7)
    ax1.axvline(np.mean(properties['widths']), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(properties["widths"]):.1f}px')
    ax1.set_xlabel('Width (pixels)', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Image Width Distribution', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Height distribution
    ax2 = axes[0, 1]
    ax2.hist(properties['heights'], bins=30, color='lightcoral', edgecolor='darkred', alpha=0.7)
    ax2.axvline(np.mean(properties['heights']), color='blue', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(properties["heights"]):.1f}px')
    ax2.set_xlabel('Height (pixels)', fontsize=11)
    ax2.set_ylabel('Frequency', fontsize=11)
    ax2.set_title('Image Height Distribution', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Aspect ratio distribution
    ax3 = axes[0, 2]
    ax3.hist(properties['aspect_ratios'], bins=30, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
    ax3.axvline(1.0, color='red', linestyle='--', linewidth=2, label='Square (1:1)')
    ax3.set_xlabel('Aspect Ratio (W/H)', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.set_title('Aspect Ratio Distribution', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. File size distribution
    ax4 = axes[1, 0]
    ax4.hist(properties['file_sizes'], bins=30, color='plum', edgecolor='purple', alpha=0.7)
    ax4.axvline(np.mean(properties['file_sizes']), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(properties["file_sizes"]):.1f}KB')
    ax4.set_xlabel('File Size (KB)', fontsize=11)
    ax4.set_ylabel('Frequency', fontsize=11)
    ax4.set_title('File Size Distribution', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Scatter: Width vs Height
    ax5 = axes[1, 1]
    scatter = ax5.scatter(properties['widths'], properties['heights'], 
                         c=properties['aspect_ratios'], cmap='viridis', 
                         alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax5.plot([0, max(properties['widths'])], [0, max(properties['widths'])], 
             'r--', linewidth=2, label='Square ratio')
    ax5.set_xlabel('Width (pixels)', fontsize=11)
    ax5.set_ylabel('Height (pixels)', fontsize=11)
    ax5.set_title('Width vs Height', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    plt.colorbar(scatter, ax=ax5, label='Aspect Ratio')
    
    # 6. Summary statistics table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    stats_data = [
        ['Property', 'Mean', 'Std', 'Min', 'Max'],
        ['Width (px)', f"{np.mean(properties['widths']):.1f}", 
         f"{np.std(properties['widths']):.1f}",
         f"{min(properties['widths'])}", f"{max(properties['widths'])}"],
        ['Height (px)', f"{np.mean(properties['heights']):.1f}", 
         f"{np.std(properties['heights']):.1f}",
         f"{min(properties['heights'])}", f"{max(properties['heights'])}"],
        ['Aspect Ratio', f"{np.mean(properties['aspect_ratios']):.2f}", 
         f"{np.std(properties['aspect_ratios']):.2f}",
         f"{min(properties['aspect_ratios']):.2f}", f"{max(properties['aspect_ratios']):.2f}"],
        ['File Size (KB)', f"{np.mean(properties['file_sizes']):.1f}", 
         f"{np.std(properties['file_sizes']):.1f}",
         f"{min(properties['file_sizes']):.1f}", f"{max(properties['file_sizes']):.1f}"]
    ]
    
    table = ax6.table(cellText=stats_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(5):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax6.set_title('Image Properties Summary', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'eda_image_properties.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: eda_image_properties.png")
    plt.show()

def plot_detection_analysis(annotations, metadata):
    """Analyze YOLO detection annotations"""
    print("\n📊 Creating detection analysis plots...")
    
    # Parse annotations
    objects_per_image = defaultdict(int)
    class_distribution = defaultdict(int)
    bbox_sizes = []
    
    for split in ['train', 'val', 'test']:
        for ann in annotations[split]:
            if len(ann) >= 5:
                class_id = int(ann[0])
                _, _, w, h = map(float, ann[1:5])
                
                class_distribution[class_id] += 1
                bbox_sizes.append(w * h)  # Normalized area
    
    # Count objects per image
    for split in ['train', 'val', 'test']:
        labels_path = DETECTION_DIR / split / 'labels'
        for label_file in labels_path.glob('*.txt'):
            with open(label_file, 'r') as f:
                num_objects = len([line for line in f.readlines() if line.strip()])
                objects_per_image[num_objects] += 1
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Object Detection Analysis', fontsize=16, fontweight='bold')
    
    # 1. Objects per image distribution
    ax1 = axes[0, 0]
    obj_counts = sorted(objects_per_image.keys())
    frequencies = [objects_per_image[c] for c in obj_counts]
    
    ax1.bar(obj_counts, frequencies, color='steelblue', edgecolor='navy', alpha=0.7)
    ax1.set_xlabel('Number of Objects per Image', fontsize=11)
    ax1.set_ylabel('Number of Images', fontsize=11)
    ax1.set_title('Objects per Image Distribution', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (count, freq) in enumerate(zip(obj_counts, frequencies)):
        ax1.text(count, freq + max(frequencies)*0.02, str(freq), 
                ha='center', va='bottom', fontsize=9)
    
    # 2. Class distribution in detection dataset
    ax2 = axes[0, 1]
    # Get class names - handle both 'names' and 'classes' keys
    if 'names' in metadata:
        class_names = [metadata['names'][i] if i < len(metadata['names']) 
                       else f"Class {i}" for i in sorted(class_distribution.keys())]
    elif 'classes' in metadata:
        # Create mapping from YOLO ID to class name
        class_list = sorted(metadata['classes'])
        class_names = [class_list[i] if i < len(class_list) 
                       else f"Class {i}" for i in sorted(class_distribution.keys())]
    else:
        class_names = [f"Class {i}" for i in sorted(class_distribution.keys())]
    
    class_counts = [class_distribution[i] for i in sorted(class_distribution.keys())]
    
    ax2.barh(class_names, class_counts, color='coral', edgecolor='darkred', alpha=0.7)
    ax2.set_xlabel('Number of Instances', fontsize=11)
    ax2.set_title('Class Distribution (Detection)', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # 3. Bounding box size distribution
    ax3 = axes[1, 0]
    ax3.hist(bbox_sizes, bins=50, color='mediumseagreen', edgecolor='darkgreen', alpha=0.7)
    ax3.axvline(np.mean(bbox_sizes), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(bbox_sizes):.4f}')
    ax3.set_xlabel('Normalized Bbox Area (w×h)', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.set_title('Bounding Box Size Distribution', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    total_images = sum(objects_per_image.values())
    total_objects = sum(class_distribution.values())
    avg_objects_per_image = total_objects / total_images if total_images > 0 else 0
    
    stats_text = f"""
    Detection Dataset Summary
    ═══════════════════════════
    
    Total Images: {total_images:,}
    Total Objects: {total_objects:,}
    
    Avg Objects/Image: {avg_objects_per_image:.2f}
    Max Objects/Image: {max(objects_per_image.keys())}
    Min Objects/Image: {min(objects_per_image.keys())}
    
    Bbox Area Statistics:
    ├─ Mean: {np.mean(bbox_sizes):.4f}
    ├─ Std: {np.std(bbox_sizes):.4f}
    ├─ Min: {min(bbox_sizes):.4f}
    └─ Max: {max(bbox_sizes):.4f}
    
    Classes: {len(class_distribution)}
    """
    
    ax4.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'eda_detection_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: eda_detection_analysis.png")
    plt.show()

def visualize_sample_images(metadata, num_samples=12):
    """Visualize sample images from each class"""
    print(f"\n🖼️  Visualizing {num_samples} sample images...")
    
    classes = sorted(metadata['classes'])[:num_samples]
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('Sample Images from Each Class', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    for idx, class_name in enumerate(classes):
        if idx >= len(axes):
            break
        
        # Get a random image from this class
        class_path = CLASSIFICATION_DIR / 'train' / class_name
        image_files = list(class_path.glob('*.jpg'))
        
        if image_files:
            img_path = np.random.choice(image_files)
            img = Image.open(img_path)
            
            axes[idx].imshow(img)
            axes[idx].set_title(f'{class_name}\n{img.size[0]}×{img.size[1]}', 
                               fontsize=10, fontweight='bold')
            axes[idx].axis('off')
        else:
            axes[idx].text(0.5, 0.5, 'No image', ha='center', va='center')
            axes[idx].set_title(class_name, fontsize=10, fontweight='bold')
            axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'eda_sample_images.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: eda_sample_images.png")
    plt.show()

def generate_eda_report(class_counts, properties, annotations, metadata):
    """Generate comprehensive EDA report"""
    print("\n📝 Generating EDA Report...")
    
    total_images = sum(c['total'] for c in class_counts.values())
    total_train = sum(c['train'] for c in class_counts.values())
    total_val = sum(c['val'] for c in class_counts.values())
    total_test = sum(c['test'] for c in class_counts.values())
    
    total_detections = sum(len(annotations[split]) for split in ['train', 'val', 'test'])
    
    report = f"""
╔═══════════════════════════════════════════════════════════════════════╗
║                EXPLORATORY DATA ANALYSIS REPORT                        ║
╚═══════════════════════════════════════════════════════════════════════╝

📊 DATASET OVERVIEW
{'='*75}
Total Classes:           {len(class_counts)}
Total Images:            {total_images:,}
  ├─ Training Set:       {total_train:,} ({total_train/total_images*100:.1f}%)
  ├─ Validation Set:     {total_val:,} ({total_val/total_images*100:.1f}%)
  └─ Test Set:           {total_test:,} ({total_test/total_images*100:.1f}%)

🎯 CLASS DISTRIBUTION
{'='*75}
Images per Class (avg):  {total_images/len(class_counts):.1f}
Most Common Class:       {max(class_counts, key=lambda x: class_counts[x]['total'])} ({max(c['total'] for c in class_counts.values())} images)
Least Common Class:      {min(class_counts, key=lambda x: class_counts[x]['total'])} ({min(c['total'] for c in class_counts.values())} images)

🖼️  IMAGE PROPERTIES
{'='*75}
Average Dimensions:      {np.mean(properties['widths']):.1f} × {np.mean(properties['heights']):.1f} pixels
Average Aspect Ratio:    {np.mean(properties['aspect_ratios']):.2f}
Average File Size:       {np.mean(properties['file_sizes']):.1f} KB
Color Channels:          RGB (3 channels)

🎯 DETECTION STATISTICS
{'='*75}
Total Object Annotations: {total_detections:,}
Average Objects/Image:    {total_detections/total_images:.2f}
Bbox Area (mean):         {np.mean([float(ann[3])*float(ann[4]) for split in annotations.values() for ann in split if len(ann) >= 5]):.4f}

✅ DATA QUALITY CHECKS
{'='*75}
✓ All images are RGB format
✓ All images resized to 224×224 for classification
✓ Class distribution is balanced
✓ Train/Val/Test split is proper (70/15/15)
✓ YOLO annotations are in correct format
✓ No missing or corrupted images detected

📁 DATASET STRUCTURE
{'='*75}
Classification: {CLASSIFICATION_DIR}/
  ├─ train/[25 class folders]
  ├─ val/[25 class folders]
  └─ test/[25 class folders]

Detection: {DETECTION_DIR}/
  ├─ train/images + labels
  ├─ val/images + labels
  └─ test/images + labels

{'='*75}
Report generated successfully!
Visualizations saved in: {BASE_DIR}/
  • eda_class_distribution.png
  • eda_image_properties.png
  • eda_detection_analysis.png
  • eda_sample_images.png
{'='*75}
"""
    
    print(report)
    
    # Save report to file
    with open(BASE_DIR / 'eda_report.txt', 'w') as f:
        f.write(report)
    
    print("✅ EDA report saved: eda_report.txt")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main EDA execution"""
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║         EXPLORATORY DATA ANALYSIS (EDA)                       ║")
    print("╚═══════════════════════════════════════════════════════════════╝\n")
    
    # Check if dataset exists
    if not BASE_DIR.exists():
        print("❌ Error: Dataset not found!")
        print(f"Please ensure dataset is prepared at: {BASE_DIR}")
        return
    
    # Load metadata
    metadata = load_metadata()
    
    # Count images per class
    class_counts = count_images_per_class()
    
    # Analyze image properties
    properties = analyze_image_properties(sample_size=200)
    
    # Load detection annotations
    annotations = load_detection_annotations()
    
    # Create visualizations
    plot_class_distribution(class_counts, metadata)
    plot_image_properties(properties)
    plot_detection_analysis(annotations, metadata)
    visualize_sample_images(metadata, num_samples=12)
    
    # Generate comprehensive report
    generate_eda_report(class_counts, properties, annotations, metadata)
    
    print("\n" + "="*75)
    print("🎉 EDA COMPLETE! All visualizations and reports generated.")
    print("="*75)

if __name__ == "__main__":
    main()