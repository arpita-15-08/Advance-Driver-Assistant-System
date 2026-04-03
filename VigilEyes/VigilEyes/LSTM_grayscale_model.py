# train_improved_model_grayscale.py
"""
Improved LSTM Training for Grayscale (IR-simulated) Data
Loads: X_train_lstm_grayscale.npy and y_train_lstm_grayscale.npy
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import os

# ============================================================================
# STEP 1: ENHANCED FEATURE EXTRACTION
# ============================================================================
def add_discriminative_features(X):
    """
    Add features that help distinguish Yawning from Microsleep
    Assumes X shape: (samples, timesteps, features)
    Features order: [EAR, MAR, head_pitch, head_yaw, head_roll, ...]
    """
    print("Adding discriminative features...")
    
    # Feature indices (based on your CSV: ear, mar, pitch, yaw, roll)
    EAR_IDX = 0  # Eye Aspect Ratio
    MAR_IDX = 1  # Mouth Aspect Ratio
    
    samples, timesteps, features = X.shape
    
    # Create new features array (adding 5 new features)
    enhanced_X = np.zeros((samples, timesteps, features + 5))
    
    # Copy original features
    enhanced_X[:, :, :features] = X
    
    print(f"Processing {samples} sequences...")
    
    for i in range(samples):
        # Feature 1: Mouth-Eye Correlation (HIGH for yawning, LOW for microsleep)
        mouth_eye_corr = X[i, :, MAR_IDX] * (1 - X[i, :, EAR_IDX])
        enhanced_X[i, :, features] = mouth_eye_corr
        
        # Feature 2: Eye closure velocity (sudden for blinks, gradual for microsleep)
        ear_velocity = np.gradient(X[i, :, EAR_IDX])
        enhanced_X[i, :, features + 1] = ear_velocity
        
        # Feature 3: Mouth opening velocity (fast for talking, slow for yawning)
        mar_velocity = np.gradient(X[i, :, MAR_IDX])
        enhanced_X[i, :, features + 2] = mar_velocity
        
        # Feature 4: Eye closure stability (stable low = microsleep, variable = blinking)
        ear_rolling_std = np.array([np.std(X[i, max(0, t-5):t+1, EAR_IDX]) 
                                    for t in range(timesteps)])
        enhanced_X[i, :, features + 3] = ear_rolling_std
        
        # Feature 5: Cumulative eye closure duration
        cumulative_closure = np.cumsum(X[i, :, EAR_IDX] < 0.2)  # Threshold 0.2 for closed eyes
        enhanced_X[i, :, features + 4] = cumulative_closure
    
    print(f"✓ Features enhanced: {features} → {features + 5}")
    return enhanced_X

# ============================================================================
# STEP 2: ADAPTIVE SEQUENCE LENGTH
# ============================================================================
def create_adaptive_sequences(X, y, window_normal=30, window_yawn=30, window_microsleep=45):
    """
    Use longer sequences for microsleep detection
    """
    print(f"Creating adaptive sequences...")
    print(f"  Normal:     {window_normal} frames")
    print(f"  Yawning:    {window_yawn} frames")
    print(f"  Microsleep: {window_microsleep} frames")
    
    max_window = max(window_normal, window_yawn, window_microsleep)
    samples, timesteps, features = X.shape
    
    X_adaptive = np.zeros((samples, max_window, features))
    
    microsleep_extended = 0
    normal_padded = 0
    
    for i in range(samples):
        if y[i] == 2:  # Microsleep - use longer window
            if timesteps < window_microsleep:
                # Interpolate to create longer sequence
                X_adaptive[i] = np.array([np.interp(
                    np.linspace(0, timesteps-1, window_microsleep),
                    np.arange(timesteps),
                    X[i, :, f]
                ) for f in range(features)]).T
                microsleep_extended += 1
            else:
                X_adaptive[i] = X[i]
        else:
            # For Normal and Yawning, pad with last values
            X_adaptive[i, :timesteps] = X[i]
            if timesteps < max_window:
                X_adaptive[i, timesteps:] = X[i, -1]  # Repeat last frame
                normal_padded += 1
    
    print(f"✓ Microsleep sequences extended: {microsleep_extended}")
    print(f"✓ Normal/Yawning sequences padded: {normal_padded}")
    
    return X_adaptive

# ============================================================================
# STEP 3: DATA AUGMENTATION
# ============================================================================
def augment_drowsy_classes(X, y, augment_factor=1):
    """
    Augment Yawning and Microsleep classes to improve separation
    """
    print(f"Augmenting drowsy classes (factor={augment_factor})...")
    
    augmented_X = [X]
    augmented_y = [y]
    
    EAR_IDX = 0
    MAR_IDX = 1
    
    for aug_round in range(augment_factor):
        X_aug = X.copy()
        
        yawn_augmented = 0
        micro_augmented = 0
        
        for i in range(len(X)):
            if y[i] == 1:  # Yawning - add mouth variations
                mouth_noise = np.random.normal(0, 0.02, X[i, :, MAR_IDX].shape)
                X_aug[i, :, MAR_IDX] = np.clip(X[i, :, MAR_IDX] + mouth_noise, 0, 1)
                yawn_augmented += 1
                
            elif y[i] == 2:  # Microsleep - add eye closure variations
                eye_noise = np.random.normal(0, 0.015, X[i, :, EAR_IDX].shape)
                X_aug[i, :, EAR_IDX] = np.clip(X[i, :, EAR_IDX] + eye_noise, 0, 1)
                micro_augmented += 1
        
        augmented_X.append(X_aug)
        augmented_y.append(y)
        
        print(f"  Round {aug_round + 1}: Yawning={yawn_augmented}, Microsleep={micro_augmented}")
    
    X_final = np.vstack(augmented_X)
    y_final = np.concatenate(augmented_y)
    
    print(f"✓ Data augmented: {len(X)} → {len(X_final)} samples")
    return X_final, y_final

# ============================================================================
# STEP 4: CUSTOM LEARNING RATE SCHEDULE
# ============================================================================
def lr_schedule(epoch, lr):
    """Learning rate schedule with warmup"""
    if epoch < 5:
        return 0.001 * (epoch + 1) / 5  # Warmup
    elif epoch < 30:
        return 0.001
    elif epoch < 60:
        return 0.0005
    else:
        return 0.0001

# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================
def main():
    print("="*70)
    print("IMPROVED LSTM TRAINING - GRAYSCALE/IR-SIMULATED DATA")
    print("="*70)
    
    # 1. Load grayscale data
    print("\n[1/8] Loading grayscale data...")
    
    # Check if files exist
    if not os.path.exists('X_train_lstm_grayscale.npy'):
        print("✗ ERROR: X_train_lstm_grayscale.npy not found!")
        print("Please run the feature extraction script first.")
        return
    
    if not os.path.exists('y_train_lstm_grayscale.npy'):
        print("✗ ERROR: y_train_lstm_grayscale.npy not found!")
        print("Please run the feature extraction script first.")
        return
    
    X = np.load('X_train_lstm_Grayscale.npy')
    y = np.load('y_train_lstm_Grayscale.npy')
    
    print(f"✓ Loaded: X shape {X.shape}, y shape {y.shape}")
    print(f"  X dtype: {X.dtype}")
    print(f"  y dtype: {y.dtype}")
    
    # Display class distribution
    unique, counts = np.unique(y, return_counts=True)
    class_names = ['Normal', 'Yawning', 'Microsleep']
    print("\nOriginal class distribution:")
    for cls_idx, count in zip(unique, counts):
        if cls_idx < len(class_names):
            print(f"  {class_names[cls_idx]}: {count} sequences")
    
    # 2. Add discriminative features
    print("\n[2/8] Enhancing features...")
    X_enhanced = add_discriminative_features(X)
    
    # 3. Create adaptive sequences (longer for microsleep)
    print("\n[3/8] Creating adaptive sequences...")
    X_adaptive = create_adaptive_sequences(X_enhanced, y, 
                                          window_normal=30, 
                                          window_yawn=30, 
                                          window_microsleep=45)
    
    # 4. Data augmentation
    print("\n[4/8] Augmenting data...")
    X_augmented, y_augmented = augment_drowsy_classes(X_adaptive, y, augment_factor=1)
    
    # Display augmented class distribution
    unique, counts = np.unique(y_augmented, return_counts=True)
    print("\nAugmented class distribution:")
    for cls_idx, count in zip(unique, counts):
        if cls_idx < len(class_names):
            print(f"  {class_names[cls_idx]}: {count} sequences")
    
    # 5. Train-validation split
    print("\n[5/8] Splitting data...")
    X_train, X_val, y_train, y_val = train_test_split(
        X_augmented, y_augmented, 
        test_size=0.2, 
        random_state=42, 
        stratify=y_augmented
    )
    print(f"✓ Train: {X_train.shape}, Val: {X_val.shape}")
    
    # 6. Calculate class weights with boost for Microsleep
    print("\n[6/8] Calculating class weights...")
    weights = class_weight.compute_class_weight('balanced', 
                                                classes=np.unique(y_train), 
                                                y=y_train)
    
    # Boost microsleep weight by 30% to reduce confusion
    class_weights_dict = {
        0: weights[0],        # Normal
        1: weights[1],        # Yawning
        2: weights[2] * 1.3   # Microsleep (BOOSTED)
    }
    print(f"Class weights:")
    for cls_idx, weight in class_weights_dict.items():
        print(f"  {class_names[cls_idx]}: {weight:.4f}")
    
    # 7. Build improved model architecture
    print("\n[7/8] Building model...")
    model = Sequential([
        # Bidirectional LSTM to capture forward and backward temporal patterns
        Bidirectional(LSTM(64, return_sequences=True), 
                     input_shape=(X_train.shape[1], X_train.shape[2])),
        BatchNormalization(),
        Dropout(0.3),
        
        # Second bidirectional LSTM layer
        Bidirectional(LSTM(64, return_sequences=True)),
        BatchNormalization(),
        Dropout(0.3),
        
        # Final LSTM layer
        LSTM(32, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),
        
        # Dense layers with increased capacity
        Dense(64, activation='relu'),
        Dropout(0.3),
        
        Dense(32, activation='relu'),
        Dropout(0.2),
        
        # Output layer
        Dense(3, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    # Count parameters
    trainable_params = np.sum([np.prod(v.shape) for v in model.trainable_weights])
    print(f"\nTotal trainable parameters: {trainable_params:,}")
    
    # 8. Setup callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),
        LearningRateScheduler(lr_schedule, verbose=1)
    ]
    
    # 9. Train the model
    print("\n[8/8] Training model...")
    print("="*70)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,  # Smaller batch for better gradients
        class_weight=class_weights_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    # 10. Save everything
    print("\n" + "="*70)
    print("SAVING RESULTS...")
    print("="*70)
    
    # Save model
    model.save('drowsiness_lstm_grayscale.h5')
    print("✓ Model saved: drowsiness_lstm_grayscale.h5")
    
    # Save training history
    np.save('training_history_grayscale.npy', history.history)
    print("✓ History saved: training_history_grayscale.npy")
    
    # Save processed data for evaluation
    np.save('X_val_processed_grayscale.npy', X_val)
    np.save('y_val_processed_grayscale.npy', y_val)
    print("✓ Validation data saved")
    
    # 11. Evaluation
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)
    
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    
    print(f"Training Accuracy:   {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"Training Loss:       {train_loss:.4f}")
    print(f"Validation Loss:     {val_loss:.4f}")
    
    # Get best epoch from history
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_val_acc = np.max(history.history['val_accuracy'])
    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  - drowsiness_lstm_grayscale.h5")
    print("  - training_history_grayscale.npy")
    print("  - X_val_processed_grayscale.npy")
    print("  - y_val_processed_grayscale.npy")
    
    print("\nNext steps:")
    print("1. Run: python visualize_results_grayscale.py")
    print("2. Compare with RGB model results")
    print("3. Test on real IR camera data")

if __name__ == "__main__":
    main()