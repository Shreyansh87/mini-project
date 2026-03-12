# =============================================================================
# LUNG DISEASE CLASSIFICATION - COMPLETE FIXED TRAINING SCRIPT
# =============================================================================
# Run this entire script in your Jupyter notebook as a single cell or 
# copy sections into separate cells
# 
# FIXES INCLUDED:
# 1. Class weights for imbalanced data
# 2. Oversampling minority classes
# 3. Stronger data augmentation
# 4. Better learning rate schedule
# 5. Label smoothing for better generalization
# =============================================================================

print("="*70)
print("LUNG DISEASE CLASSIFICATION - IMPROVED TRAINING")
print("="*70)

# -----------------------------------------------------------------------------
# PART 1: IMPORTS
# -----------------------------------------------------------------------------
import os
import sys
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Install packages if needed
try:
    import cv2
except ImportError:
    print("Installing opencv-python...")
    os.system(f'{sys.executable} -m pip install opencv-python --quiet')
    import cv2

try:
    import tensorflow as tf
except ImportError:
    print("Installing tensorflow...")
    os.system(f'{sys.executable} -m pip install tensorflow --quiet')
    import tensorflow as tf

from PIL import Image
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns

print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# -----------------------------------------------------------------------------
# PART 2: CONFIGURATION
# -----------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

CONFIG = {
    'IMG_SIZE': 224,
    'BATCH_SIZE': 16,
    'EPOCHS': 30,
    'LEARNING_RATE': 0.0001,     # Safe LR for transfer learning
    'DROPOUT_RATE': 0.5,
    'VALIDATION_SPLIT': 0.15,
    'TEST_SPLIT': 0.15,
}

BASE_PATH = r'c:\Users\KIIT0001\Desktop\Mini project'
CLASS_NAMES = ['covid', 'non-covid', 'normal']
NUM_CLASSES = len(CLASS_NAMES)

DATA_DIRS = {
    'covid': os.path.join(BASE_PATH, 'covid'),
    'non-covid': os.path.join(BASE_PATH, 'non-covid'),
    'normal': os.path.join(BASE_PATH, 'normal')
}

print("\nConfiguration:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")

# -----------------------------------------------------------------------------
# PART 3: DATA LOADING
# -----------------------------------------------------------------------------
def load_and_preprocess_image(image_path, target_size=(224, 224)):
    """Load and preprocess image."""
    try:
        img = cv2.imread(image_path)
        if img is None:
            img = np.array(Image.open(image_path).convert('RGB'))
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
        img = img.astype(np.float32) / 255.0
        return img
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return None

def load_dataset(data_dirs, target_size=(224, 224)):
    """Load all images from dataset."""
    images = []
    labels = []
    label_names = list(data_dirs.keys())
    
    for label_idx, (class_name, dir_path) in enumerate(data_dirs.items()):
        print(f"Loading {class_name}...")
        if not os.path.exists(dir_path):
            continue
        
        image_files = [f for f in os.listdir(dir_path) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in image_files:
            img_path = os.path.join(dir_path, img_file)
            img = load_and_preprocess_image(img_path, target_size)
            if img is not None:
                images.append(img)
                labels.append(label_idx)
        
        print(f"  Loaded: {sum(1 for l in labels if l == label_idx)} images")
    
    return np.array(images), np.array(labels), label_names

# Load data
print("\n" + "="*70)
print("LOADING DATASET")
print("="*70)
X, y, label_names = load_dataset(DATA_DIRS, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']))
print(f"\nTotal: {len(X)} images, {NUM_CLASSES} classes")

# -----------------------------------------------------------------------------
# PART 4: HANDLE CLASS IMBALANCE - OVERSAMPLE MINORITY CLASSES
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("BALANCING CLASSES (OVERSAMPLING)")
print("="*70)

def balance_dataset(X, y, method='oversample'):
    """Balance dataset by oversampling minority classes."""
    unique, counts = np.unique(y, return_counts=True)
    max_count = max(counts)
    
    print("Original distribution:")
    for i, (cls, count) in enumerate(zip(unique, counts)):
        print(f"  {label_names[cls]}: {count}")
    
    X_balanced = []
    y_balanced = []
    
    for class_idx in unique:
        class_mask = y == class_idx
        X_class = X[class_mask]
        y_class = y[class_mask]
        
        current_count = len(X_class)
        X_balanced.append(X_class)
        y_balanced.append(y_class)
        
        # Oversample to match max class
        if current_count < max_count:
            # Calculate how many more samples needed
            samples_needed = max_count - current_count
            
            # Randomly select and augment
            indices = np.random.choice(current_count, samples_needed, replace=True)
            X_extra = X_class[indices].copy()
            
            # Apply random augmentation to oversampled images
            for i in range(len(X_extra)):
                # Random horizontal flip
                if np.random.random() > 0.5:
                    X_extra[i] = np.fliplr(X_extra[i])
                # Random brightness
                X_extra[i] = np.clip(X_extra[i] * (0.8 + np.random.random() * 0.4), 0, 1)
                # Small noise
                X_extra[i] = np.clip(X_extra[i] + np.random.normal(0, 0.02, X_extra[i].shape), 0, 1)
            
            y_extra = np.full(samples_needed, class_idx)
            X_balanced.append(X_extra)
            y_balanced.append(y_extra)
    
    X_balanced = np.concatenate(X_balanced)
    y_balanced = np.concatenate(y_balanced)
    
    # Shuffle
    indices = np.random.permutation(len(X_balanced))
    X_balanced = X_balanced[indices]
    y_balanced = y_balanced[indices]
    
    print("\nBalanced distribution:")
    unique, counts = np.unique(y_balanced, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"  {label_names[cls]}: {count}")
    
    return X_balanced, y_balanced

X_balanced, y_balanced = balance_dataset(X, y)
print(f"\nTotal balanced samples: {len(X_balanced)}")

# -----------------------------------------------------------------------------
# PART 5: TRAIN/VAL/TEST SPLIT
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("SPLITTING DATA")
print("="*70)

# Split balanced data
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_balanced, y_balanced,
    test_size=CONFIG['TEST_SPLIT'],
    random_state=SEED,
    stratify=y_balanced
)

val_size = CONFIG['VALIDATION_SPLIT'] / (1 - CONFIG['TEST_SPLIT'])
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=val_size,
    random_state=SEED,
    stratify=y_train_val
)

print(f"Training:   {len(X_train)} samples")
print(f"Validation: {len(X_val)} samples")
print(f"Test:       {len(X_test)} samples")

# Convert to categorical with label smoothing
def to_categorical_smooth(y, num_classes, smoothing=0.1):
    """One-hot encode with label smoothing."""
    y_cat = keras.utils.to_categorical(y, num_classes)
    y_cat = y_cat * (1 - smoothing) + smoothing / num_classes
    return y_cat

y_train_cat = to_categorical_smooth(y_train, NUM_CLASSES, smoothing=0.1)
y_val_cat = keras.utils.to_categorical(y_val, NUM_CLASSES)
y_test_cat = keras.utils.to_categorical(y_test, NUM_CLASSES)

# Calculate class weights
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
print(f"\nClass weights: {class_weight_dict}")

# -----------------------------------------------------------------------------
# PART 6: DATA AUGMENTATION
# -----------------------------------------------------------------------------
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(X_train, y_train_cat, batch_size=CONFIG['BATCH_SIZE'], shuffle=True)
val_generator = val_datagen.flow(X_val, y_val_cat, batch_size=CONFIG['BATCH_SIZE'], shuffle=False)

print(f"\nTraining batches per epoch: {len(train_generator)}")

# -----------------------------------------------------------------------------
# PART 7: BUILD IMPROVED MODEL
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("BUILDING MODEL")
print("="*70)

def build_model(num_classes, input_shape=(224, 224, 3)):
    """Build EfficientNet model with simpler head."""
    
    # Base model
    base = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling=None
    )
    base.trainable = False
    
    # Simpler custom head - less regularization
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    return model, base

model, base_model = build_model(NUM_CLASSES)

# Compile with higher initial learning rate
model.compile(
    optimizer=Adam(learning_rate=CONFIG['LEARNING_RATE']),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(f"Total parameters: {model.count_params():,}")
print(f"Trainable parameters: {sum([np.prod(v.shape) for v in model.trainable_weights]):,}")

# -----------------------------------------------------------------------------
# PART 8: CALLBACKS
# -----------------------------------------------------------------------------
early_stop = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

checkpoint = callbacks.ModelCheckpoint(
    filepath=os.path.join(BASE_PATH, 'best_model_fixed.keras'),
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Learning rate warmup
class WarmUpLearningRateScheduler(callbacks.Callback):
    def __init__(self, warmup_epochs=3, initial_lr=0.0001, target_lr=0.001):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.initial_lr = initial_lr
        self.target_lr = target_lr
        
    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.initial_lr + (self.target_lr - self.initial_lr) * (epoch / self.warmup_epochs)
            self.model.optimizer.learning_rate.assign(lr)
            print(f"\nWarmup LR: {lr:.6f}")

warmup = WarmUpLearningRateScheduler(warmup_epochs=3, initial_lr=0.00005, target_lr=0.0001)

callback_list = [early_stop, reduce_lr, checkpoint, warmup]

# -----------------------------------------------------------------------------
# PART 9: PHASE 1 - TRANSFER LEARNING
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("PHASE 1: TRANSFER LEARNING (Frozen Base)")
print("="*70)

history1 = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    class_weight=class_weight_dict,
    callbacks=callback_list,
    verbose=1
)

# -----------------------------------------------------------------------------
# PART 10: PHASE 2 - FINE-TUNING
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("PHASE 2: FINE-TUNING")
print("="*70)

# Unfreeze last 40 layers
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

trainable_count = sum([1 for layer in base_model.layers if layer.trainable])
print(f"Unfroze {trainable_count} layers for fine-tuning")

# Recompile with much lower LR
model.compile(
    optimizer=Adam(learning_rate=0.00005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Remove warmup for fine-tuning
callback_list_ft = [early_stop, reduce_lr, checkpoint]

history2 = model.fit(
    train_generator,
    epochs=CONFIG['EPOCHS'],
    validation_data=val_generator,
    class_weight=class_weight_dict,
    callbacks=callback_list_ft,
    verbose=1
)

# -----------------------------------------------------------------------------
# PART 11: EVALUATION
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("EVALUATION")
print("="*70)

# Load best model
best_path = os.path.join(BASE_PATH, 'best_model_fixed.keras')
if os.path.exists(best_path):
    model = keras.models.load_model(best_path)
    print("Loaded best model from checkpoint")

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n*** TEST ACCURACY: {test_acc*100:.2f}% ***")

# Predictions
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

# Classification Report
print("\nClassification Report:")
print("="*60)
print(classification_report(y_test, y_pred, target_names=label_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_names, yticklabels=label_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix (Accuracy: {test_acc*100:.2f}%)')
plt.tight_layout()
plt.savefig(os.path.join(BASE_PATH, 'confusion_matrix_fixed.png'), dpi=150)
plt.show()

# Per-class accuracy
print("\nPer-Class Accuracy:")
for i, name in enumerate(label_names):
    mask = y_test == i
    if np.sum(mask) > 0:
        acc = np.mean(y_pred[mask] == i) * 100
        print(f"  {name}: {acc:.1f}%")

# Save final model
model.save(os.path.join(BASE_PATH, 'lung_disease_model_final.keras'))
print(f"\n✅ Model saved to: {os.path.join(BASE_PATH, 'lung_disease_model_final.keras')}")

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
