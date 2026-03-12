# ============================================================
# LUNG DISEASE CLASSIFICATION - FIX FOR CLASS IMBALANCE
# ============================================================
# Run these cells AFTER loading your data (X, y, label_names)
# This fixes the class imbalance problem causing 0% accuracy 
# for non-covid and normal classes
# ============================================================

# STEP 1: Calculate Class Weights
# ============================================================
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Calculate balanced class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

# Create dictionary for Keras
class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}

print("Class Weights (to balance training):")
for i, (name, weight) in enumerate(zip(label_names, class_weights)):
    count = np.sum(y_train == i)
    print(f"  {name}: weight={weight:.3f} (samples={count})")


# STEP 2: Oversample Minority Classes (SMOTE-like approach)
# ============================================================
def oversample_minority_classes(X, y, target_ratio=1.0):
    """
    Oversample minority classes to balance the dataset.
    
    Args:
        X: Images array
        y: Labels array
        target_ratio: Target ratio relative to majority class (1.0 = equal)
    
    Returns:
        Balanced X and y arrays
    """
    unique, counts = np.unique(y, return_counts=True)
    max_count = int(max(counts) * target_ratio)
    
    X_balanced = []
    y_balanced = []
    
    for class_idx in unique:
        class_mask = y == class_idx
        X_class = X[class_mask]
        y_class = y[class_mask]
        
        current_count = len(X_class)
        
        if current_count < max_count:
            # Oversample by repeating and adding slight variations
            repeats_needed = max_count - current_count
            indices = np.random.choice(current_count, repeats_needed, replace=True)
            X_oversampled = X_class[indices]
            y_oversampled = y_class[indices]
            
            # Add slight noise/augmentation to oversampled images
            noise = np.random.normal(0, 0.01, X_oversampled.shape)
            X_oversampled = np.clip(X_oversampled + noise, 0, 1)
            
            X_balanced.append(np.concatenate([X_class, X_oversampled]))
            y_balanced.append(np.concatenate([y_class, y_oversampled]))
        else:
            X_balanced.append(X_class)
            y_balanced.append(y_class)
    
    X_balanced = np.concatenate(X_balanced)
    y_balanced = np.concatenate(y_balanced)
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(X_balanced))
    return X_balanced[shuffle_idx], y_balanced[shuffle_idx]

# Apply oversampling
print("\nBefore oversampling:")
for i, name in enumerate(label_names):
    print(f"  {name}: {np.sum(y_train == i)}")

X_train_balanced, y_train_balanced = oversample_minority_classes(X_train, y_train, target_ratio=0.8)

print("\nAfter oversampling:")
for i, name in enumerate(label_names):
    print(f"  {name}: {np.sum(y_train_balanced == i)}")


# STEP 3: Enhanced Data Augmentation for better generalization
# ============================================================
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen_balanced = ImageDataGenerator(
    rotation_range=20,              # Increased rotation
    width_shift_range=0.15,         # More shift
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],    # Add brightness variation
    fill_mode='nearest'
)

# Convert balanced labels to categorical
y_train_balanced_cat = keras.utils.to_categorical(y_train_balanced, NUM_CLASSES)

# Create balanced generator
train_generator_balanced = train_datagen_balanced.flow(
    X_train_balanced, y_train_balanced_cat,
    batch_size=CONFIG['BATCH_SIZE'],
    shuffle=True
)

print(f"\nBalanced training samples: {len(X_train_balanced)}")
print(f"Batches per epoch: {len(train_generator_balanced)}")


# STEP 4: Rebuild Model with Better Architecture
# ============================================================
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

def create_improved_model(num_classes, input_shape=(224, 224, 3)):
    """
    Create improved EfficientNet model with better regularization.
    """
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling='avg'
    )
    
    # Freeze base initially
    base_model.trainable = False
    
    # Build model with more regularization
    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=l2(0.01))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=l2(0.01))(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    
    return model, base_model

# Create new model
model_v2, base_model_v2 = create_improved_model(NUM_CLASSES)

# Use Focal Loss for class imbalance (alternative to class weights)
# Or use standard categorical crossentropy with class weights
model_v2.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel v2 created with improved architecture!")


# STEP 5: Train with Class Weights
# ============================================================
from tensorflow.keras import callbacks

# Callbacks
early_stopping_v2 = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=7,
    restore_best_weights=True,
    verbose=1
)

reduce_lr_v2 = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

model_checkpoint_v2 = callbacks.ModelCheckpoint(
    filepath=os.path.join(BASE_PATH, 'best_lung_model_v2.keras'),
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

callback_list_v2 = [early_stopping_v2, reduce_lr_v2, model_checkpoint_v2]

print("="*60)
print("TRAINING WITH CLASS WEIGHTS & BALANCED DATA")
print("="*60)

# Train Phase 1 - Transfer Learning with balanced data
history_v2_phase1 = model_v2.fit(
    train_generator_balanced,
    epochs=15,
    validation_data=val_generator,
    class_weight=class_weight_dict,  # Use class weights!
    callbacks=callback_list_v2,
    verbose=1
)


# STEP 6: Fine-tuning Phase
# ============================================================
print("\n" + "="*60)
print("FINE-TUNING PHASE")
print("="*60)

# Unfreeze last 30 layers
base_model_v2.trainable = True
for layer in base_model_v2.layers[:-30]:
    layer.trainable = False

# Recompile with lower LR
model_v2.compile(
    optimizer=Adam(learning_rate=0.00001),  # Much lower LR
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Continue training
history_v2_phase2 = model_v2.fit(
    train_generator_balanced,
    epochs=20,
    validation_data=val_generator,
    class_weight=class_weight_dict,
    callbacks=callback_list_v2,
    verbose=1
)


# STEP 7: Evaluate Improved Model
# ============================================================
print("\n" + "="*60)
print("EVALUATION OF IMPROVED MODEL")
print("="*60)

# Load best model
best_model_path_v2 = os.path.join(BASE_PATH, 'best_lung_model_v2.keras')
if os.path.exists(best_model_path_v2):
    model_v2 = keras.models.load_model(best_model_path_v2)
    print("Loaded best model from checkpoint")

# Evaluate
test_loss_v2, test_acc_v2 = model_v2.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy: {test_acc_v2*100:.2f}%")

# Predictions
y_pred_v2 = np.argmax(model_v2.predict(X_test, verbose=0), axis=1)

# Classification Report
from sklearn.metrics import classification_report, confusion_matrix

print("\nClassification Report (Improved Model):")
print("="*60)
print(classification_report(y_test, y_pred_v2, target_names=label_names))

# Confusion Matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm_v2 = confusion_matrix(y_test, y_pred_v2)

plt.figure(figsize=(10, 8))
sns.heatmap(cm_v2, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_names, yticklabels=label_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Improved Model')
plt.tight_layout()
plt.savefig(os.path.join(BASE_PATH, 'confusion_matrix_v2.png'), dpi=150)
plt.show()

print("\n✅ Training complete! Check if all classes now have non-zero metrics.")
