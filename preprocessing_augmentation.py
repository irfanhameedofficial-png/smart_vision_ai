"""
Step 1.3 & 1.4: Data Preprocessing and Augmentation
====================================================
Comprehensive preprocessing pipeline including:
- Image normalization and standardization
- Data augmentation techniques
- TensorFlow/Keras data generators
- Preprocessing verification
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Install required packages
print("Installing required packages...")
os.system("pip install -q tensorflow pillow opencv-python albumentations")

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

import cv2
import albumentations as A

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path("coco_prepared_dataset")
CLASSIFICATION_DIR = BASE_DIR / "classification"

# Image parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 25

# Augmentation parameters
ROTATION_RANGE = 15
BRIGHTNESS_RANGE = (0.8, 1.2)
ZOOM_RANGE = 0.2
HORIZONTAL_FLIP = True

# ============================================================================
# DATA GENERATORS - BASIC AUGMENTATION
# ============================================================================

def create_basic_generators():
    """Create basic Keras ImageDataGenerators with augmentation"""
    print("\n🔄 Creating Basic Data Generators...")
    
    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,  # Normalize to [0, 1]
        rotation_range=ROTATION_RANGE,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=ZOOM_RANGE,
        horizontal_flip=HORIZONTAL_FLIP,
        brightness_range=BRIGHTNESS_RANGE,
        fill_mode='nearest'
    )
    
    # Validation and test generators (no augmentation, only rescaling)
    val_test_datagen = ImageDataGenerator(
        rescale=1./255
    )
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        CLASSIFICATION_DIR / 'train',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        CLASSIFICATION_DIR / 'val',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        CLASSIFICATION_DIR / 'test',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"✅ Train samples: {train_generator.samples}")
    print(f"✅ Validation samples: {val_generator.samples}")
    print(f"✅ Test samples: {test_generator.samples}")
    print(f"✅ Number of classes: {train_generator.num_classes}")
    
    return train_generator, val_generator, test_generator

# ============================================================================
# ADVANCED AUGMENTATION WITH ALBUMENTATIONS
# ============================================================================

def create_advanced_augmentation():
    """Create advanced augmentation pipeline using Albumentations"""
    print("\n🎨 Creating Advanced Augmentation Pipeline...")
    
    augmentation = A.Compose([
        # Geometric transformations
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=15,
            p=0.5
        ),
        
        # Color augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3
        ),
        
        # Blur and noise
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.2),
        
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        
        # Quality degradation
        A.OneOf([
            A.ImageCompression(quality_lower=80, quality_upper=100, p=1.0),
            A.Downscale(scale_min=0.75, scale_max=0.95, p=1.0),
        ], p=0.2),
        
        # Ensure final size
        A.Resize(IMG_SIZE[0], IMG_SIZE[1]),
    ])
    
    print("✅ Advanced augmentation pipeline created")
    return augmentation

class AdvancedDataGenerator(tf.keras.utils.Sequence):
    """Custom data generator with advanced augmentation"""
    
    def __init__(self, directory, batch_size, augmentation=None, shuffle=True):
        self.directory = Path(directory)
        self.batch_size = batch_size
        self.augmentation = augmentation
        self.shuffle = shuffle
        
        # Load all image paths and labels
        self.image_paths = []
        self.labels = []
        self.class_names = sorted([d.name for d in self.directory.iterdir() if d.is_dir()])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        for class_name in self.class_names:
            class_path = self.directory / class_name
            for img_path in class_path.glob('*.jpg'):
                self.image_paths.append(str(img_path))
                self.labels.append(self.class_to_idx[class_name])
        
        self.indices = np.arange(len(self.image_paths))
        self.on_epoch_end()
    
    def __len__(self):
        return int(np.ceil(len(self.image_paths) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        batch_images = []
        batch_labels = []
        
        for i in batch_indices:
            # Load image
            img = cv2.imread(self.image_paths[i])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Apply augmentation
            if self.augmentation:
                augmented = self.augmentation(image=img)
                img = augmented['image']
            else:
                img = cv2.resize(img, IMG_SIZE)
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            
            batch_images.append(img)
            batch_labels.append(self.labels[i])
        
        # Convert to arrays
        X = np.array(batch_images)
        y = tf.keras.utils.to_categorical(batch_labels, num_classes=len(self.class_names))
        
        return X, y
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

def create_advanced_generators():
    """Create advanced data generators"""
    print("\n🔄 Creating Advanced Data Generators...")
    
    augmentation = create_advanced_augmentation()
    
    train_gen = AdvancedDataGenerator(
        CLASSIFICATION_DIR / 'train',
        batch_size=BATCH_SIZE,
        augmentation=augmentation,
        shuffle=True
    )
    
    val_gen = AdvancedDataGenerator(
        CLASSIFICATION_DIR / 'val',
        batch_size=BATCH_SIZE,
        augmentation=None,
        shuffle=False
    )
    
    test_gen = AdvancedDataGenerator(
        CLASSIFICATION_DIR / 'test',
        batch_size=BATCH_SIZE,
        augmentation=None,
        shuffle=False
    )
    
    print(f"✅ Train batches: {len(train_gen)}")
    print(f"✅ Validation batches: {len(val_gen)}")
    print(f"✅ Test batches: {len(test_gen)}")
    
    return train_gen, val_gen, test_gen

# ============================================================================
# MODEL-SPECIFIC PREPROCESSING
# ============================================================================

def create_model_specific_generators(model_name='vgg16'):
    """Create generators with model-specific preprocessing"""
    print(f"\n🔄 Creating {model_name.upper()} Specific Generators...")
    
    # Select preprocessing function
    preprocess_map = {
        'vgg16': vgg_preprocess,
        'resnet50': resnet_preprocess,
        'mobilenetv2': mobilenet_preprocess,
        'efficientnet': efficientnet_preprocess
    }
    
    preprocess_fn = preprocess_map.get(model_name.lower(), vgg_preprocess)
    
    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        rotation_range=ROTATION_RANGE,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=ZOOM_RANGE,
        horizontal_flip=HORIZONTAL_FLIP,
        brightness_range=BRIGHTNESS_RANGE,
        fill_mode='nearest'
    )
    
    # Validation/test generators
    val_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn
    )
    
    train_generator = train_datagen.flow_from_directory(
        CLASSIFICATION_DIR / 'train',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        CLASSIFICATION_DIR / 'val',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        CLASSIFICATION_DIR / 'test',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"✅ {model_name.upper()} generators created successfully")
    
    return train_generator, val_generator, test_generator

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_augmentation(generator, num_samples=9):
    """Visualize augmentation effects"""
    print("\n🖼️  Visualizing augmentation effects...")
    
    # Get a batch of images
    X_batch, y_batch = next(generator)
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle('Data Augmentation Examples', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    for i in range(min(num_samples, len(X_batch))):
        img = X_batch[i]
        
        # Denormalize if needed
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        
        axes[i].imshow(img)
        class_idx = np.argmax(y_batch[i])
        axes[i].set_title(f'Class: {class_idx}', fontsize=10)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'augmentation_examples.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: augmentation_examples.png")
    plt.show()

def compare_original_vs_augmented():
    """Compare original and augmented images side by side"""
    print("\n🔄 Comparing original vs augmented images...")
    
    # Load a sample image
    train_path = CLASSIFICATION_DIR / 'train'
    class_folders = [d for d in train_path.iterdir() if d.is_dir()]
    
    if not class_folders:
        print("❌ No class folders found")
        return
    
    sample_class = class_folders[0]
    image_files = list(sample_class.glob('*.jpg'))
    
    if not image_files:
        print("❌ No images found")
        return
    
    img_path = image_files[0]
    original_img = cv2.imread(str(img_path))
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    original_img = cv2.resize(original_img, IMG_SIZE)
    
    # Create augmentation
    augmentation = create_advanced_augmentation()
    
    # Generate augmented versions
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Original vs Augmented Images', fontsize=16, fontweight='bold')
    
    # Show original
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Generate and show augmented versions
    for i in range(7):
        row = i // 4
        col = (i + 1) % 4
        
        augmented = augmentation(image=original_img.copy())
        aug_img = augmented['image']
        
        axes[row, col].imshow(aug_img)
        axes[row, col].set_title(f'Augmented {i+1}', fontsize=10)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'original_vs_augmented.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: original_vs_augmented.png")
    plt.show()

def visualize_preprocessing_pipeline():
    """Visualize complete preprocessing pipeline"""
    print("\n📊 Visualizing preprocessing pipeline...")
    
    train_path = CLASSIFICATION_DIR / 'train'
    class_folders = [d for d in train_path.iterdir() if d.is_dir()]
    
    if not class_folders:
        return
    
    # Get sample images
    sample_images = []
    for class_folder in class_folders[:3]:
        img_files = list(class_folder.glob('*.jpg'))
        if img_files:
            sample_images.append((class_folder.name, img_files[0]))
    
    fig, axes = plt.subplots(len(sample_images), 4, figsize=(16, 4*len(sample_images)))
    fig.suptitle('Preprocessing Pipeline Visualization', fontsize=16, fontweight='bold')
    
    if len(sample_images) == 1:
        axes = axes.reshape(1, -1)
    
    stages = ['Original', 'Resized', 'Normalized', 'Augmented']
    
    for idx, (class_name, img_path) in enumerate(sample_images):
        # Load original
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Stage 1: Original
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title(f'{class_name}\n{stages[0]} ({img.shape[1]}×{img.shape[0]})', 
                               fontsize=10, fontweight='bold')
        axes[idx, 0].axis('off')
        
        # Stage 2: Resized
        img_resized = cv2.resize(img, IMG_SIZE)
        axes[idx, 1].imshow(img_resized)
        axes[idx, 1].set_title(f'{stages[1]} ({IMG_SIZE[0]}×{IMG_SIZE[1]})', 
                               fontsize=10, fontweight='bold')
        axes[idx, 1].axis('off')
        
        # Stage 3: Normalized
        img_normalized = img_resized.astype(np.float32) / 255.0
        axes[idx, 2].imshow(img_normalized)
        axes[idx, 2].set_title(f'{stages[2]}\n(Values: [0, 1])', 
                               fontsize=10, fontweight='bold')
        axes[idx, 2].axis('off')
        
        # Stage 4: Augmented
        augmentation = create_advanced_augmentation()
        augmented = augmentation(image=img_resized.copy())
        img_aug = augmented['image']
        img_aug_normalized = img_aug.astype(np.float32) / 255.0
        axes[idx, 3].imshow(img_aug_normalized)
        axes[idx, 3].set_title(f'{stages[3]}', fontsize=10, fontweight='bold')
        axes[idx, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'preprocessing_pipeline.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: preprocessing_pipeline.png")
    plt.show()

def plot_pixel_distribution():
    """Plot pixel value distributions before and after normalization"""
    print("\n📊 Plotting pixel distributions...")
    
    train_path = CLASSIFICATION_DIR / 'train'
    class_folders = [d for d in train_path.iterdir() if d.is_dir()]
    
    if not class_folders:
        return
    
    # Sample some images
    sample_imgs = []
    for class_folder in class_folders[:5]:
        img_files = list(class_folder.glob('*.jpg'))
        if img_files:
            img = cv2.imread(str(img_files[0]))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE)
            sample_imgs.append(img)
    
    if not sample_imgs:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Pixel Value Distribution Analysis', fontsize=16, fontweight='bold')
    
    # Before normalization
    all_pixels_before = np.concatenate([img.flatten() for img in sample_imgs])
    
    axes[0, 0].hist(all_pixels_before, bins=50, color='steelblue', edgecolor='navy', alpha=0.7)
    axes[0, 0].set_xlabel('Pixel Value', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('Before Normalization (Range: 0-255)', fontsize=12, fontweight='bold')
    axes[0, 0].axvline(np.mean(all_pixels_before), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(all_pixels_before):.1f}')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # After normalization
    all_pixels_after = all_pixels_before / 255.0
    
    axes[0, 1].hist(all_pixels_after, bins=50, color='lightcoral', edgecolor='darkred', alpha=0.7)
    axes[0, 1].set_xlabel('Pixel Value', fontsize=11)
    axes[0, 1].set_ylabel('Frequency', fontsize=11)
    axes[0, 1].set_title('After Normalization (Range: 0-1)', fontsize=12, fontweight='bold')
    axes[0, 1].axvline(np.mean(all_pixels_after), color='blue', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(all_pixels_after):.3f}')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # RGB channel distribution before
    r_before = np.concatenate([img[:,:,0].flatten() for img in sample_imgs])
    g_before = np.concatenate([img[:,:,1].flatten() for img in sample_imgs])
    b_before = np.concatenate([img[:,:,2].flatten() for img in sample_imgs])
    
    axes[1, 0].hist(r_before, bins=50, color='red', alpha=0.5, label='Red')
    axes[1, 0].hist(g_before, bins=50, color='green', alpha=0.5, label='Green')
    axes[1, 0].hist(b_before, bins=50, color='blue', alpha=0.5, label='Blue')
    axes[1, 0].set_xlabel('Pixel Value', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontsize=11)
    axes[1, 0].set_title('RGB Channels Before Normalization', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # RGB channel distribution after
    r_after = r_before / 255.0
    g_after = g_before / 255.0
    b_after = b_before / 255.0
    
    axes[1, 1].hist(r_after, bins=50, color='red', alpha=0.5, label='Red')
    axes[1, 1].hist(g_after, bins=50, color='green', alpha=0.5, label='Green')
    axes[1, 1].hist(b_after, bins=50, color='blue', alpha=0.5, label='Blue')
    axes[1, 1].set_xlabel('Pixel Value', fontsize=11)
    axes[1, 1].set_ylabel('Frequency', fontsize=11)
    axes[1, 1].set_title('RGB Channels After Normalization', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'pixel_distribution.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: pixel_distribution.png")
    plt.show()

# ============================================================================
# PREPROCESSING REPORT
# ============================================================================

def generate_preprocessing_report():
    """Generate preprocessing configuration report"""
    print("\n📝 Generating preprocessing report...")
    
    report = f"""
╔═══════════════════════════════════════════════════════════════════════╗
║            DATA PREPROCESSING & AUGMENTATION REPORT                    ║
╚═══════════════════════════════════════════════════════════════════════╝

📐 IMAGE PREPROCESSING
{'='*75}
Target Image Size:       {IMG_SIZE[0]} × {IMG_SIZE[1]} pixels
Color Space:             RGB (3 channels)
Normalization:           [0, 1] range (pixel values / 255.0)
Batch Size:              {BATCH_SIZE}

🎨 DATA AUGMENTATION TECHNIQUES
{'='*75}
Geometric Transforms:
  ├─ Rotation:           ±{ROTATION_RANGE}°
  ├─ Horizontal Flip:    {HORIZONTAL_FLIP}
  ├─ Width Shift:        ±10%
  ├─ Height Shift:       ±10%
  ├─ Shear:              ±10%
  └─ Zoom:               ±{ZOOM_RANGE*100}%

Color Adjustments:
  ├─ Brightness:         {BRIGHTNESS_RANGE[0]*100}% - {BRIGHTNESS_RANGE[1]*100}%
  ├─ Contrast:           ±20%
  └─ Hue/Saturation:     ±10 units

Quality Variations:
  ├─ Gaussian Blur:      kernel 3-5
  ├─ Gaussian Noise:     variance 10-50
  └─ Compression:        quality 80-100%

🔧 MODEL-SPECIFIC PREPROCESSING
{'='*75}
✓ VGG16:         BGR mean subtraction (ImageNet)
✓ ResNet50:      BGR mean subtraction + scaling
✓ MobileNetV2:   Normalization to [-1, 1]
✓ EfficientNet:  Normalization to [0, 1]

📊 DATA SPLIT
{'='*75}
Training Set:     70% (with augmentation)
Validation Set:   15% (no augmentation)
Test Set:         15% (no augmentation)

✅ PREPROCESSING BENEFITS
{'='*75}
1. Increased dataset diversity
2. Reduced overfitting
3. Better generalization
4. Robust to variations
5. Improved model performance

📁 GENERATED FILES
{'='*75}
• augmentation_examples.png
• original_vs_augmented.png
• preprocessing_pipeline.png
• pixel_distribution.png
• preprocessing_report.txt

{'='*75}
All preprocessing configurations ready for model training!
{'='*75}
"""
    
    print(report)
    
    with open(BASE_DIR / 'preprocessing_report.txt', 'w') as f:
        f.write(report)
    
    print("✅ Preprocessing report saved")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main preprocessing execution"""
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║      DATA PREPROCESSING & AUGMENTATION PIPELINE               ║")
    print("╚═══════════════════════════════════════════════════════════════╝\n")
    
    # Check dataset
    if not CLASSIFICATION_DIR.exists():
        print("❌ Error: Dataset not found!")
        return
    
    # Create generators
    print("\n" + "="*75)
    print("STEP 1: Creating Data Generators")
    print("="*75)
    train_gen, val_gen, test_gen = create_basic_generators()
    
    # Create advanced generators
    print("\n" + "="*75)
    print("STEP 2: Creating Advanced Generators")
    print("="*75)
    adv_train_gen, adv_val_gen, adv_test_gen = create_advanced_generators()
    
    # Visualizations
    print("\n" + "="*75)
    print("STEP 3: Generating Visualizations")
    print("="*75)
    visualize_augmentation(train_gen)
    compare_original_vs_augmented()
    visualize_preprocessing_pipeline()
    plot_pixel_distribution()
    
    # Generate report
    generate_preprocessing_report()
    
    print("\n" + "="*75)
    print("🎉 PREPROCESSING COMPLETE!")
    print("="*75)
    print("\n💡 Usage Example:")
    print("="*75)
    print("""
# For basic training:
train_gen, val_gen, test_gen = create_basic_generators()

# For model-specific preprocessing:
train_gen, val_gen, test_gen = create_model_specific_generators('vgg16')

# For advanced augmentation:
train_gen, val_gen, test_gen = create_advanced_generators()

# Start training:
model.fit(train_gen, validation_data=val_gen, epochs=50)
""")

if __name__ == "__main__":
    main()