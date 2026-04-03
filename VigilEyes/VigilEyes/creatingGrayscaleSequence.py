import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def create_sequences(file_path, window_size=30, step_size=5):
    """
    Converts tabular CSV data into 3D arrays for LSTM training.
    Shape: (Samples, Time_Steps, Features)
    """
    df = pd.read_csv(file_path)

    # --- CHANGE HERE: Select features relevant to your model ---
    # ear_norm: normalized eye ratio
    # mar: mouth aspect ratio
    # pitch/yaw/roll: head pose
    # ear_velocity: speed of eye closure
    # mar_std: helps distinguish talking (high variance) from yawning (steady peak)
    features = ['ear_norm', 'mar', 'pitch', 'yaw', 'roll', 'ear_velocity', 'mar_std']
    
    # --- CHANGE HERE: Define your class indices ---
    label_map = {'normal': 0, 'yawning': 1, 'microsleep': 2}
    df['label_idx'] = df['label'].map(label_map)

    # Pre-processing: Standardize features (LSTMs are sensitive to scale)
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])

    X, y = [], []

    # Process each video separately to prevent sequences from crossing between drivers
    video_groups = df.groupby('video_id')

    for vid_id, group in video_groups:
        group = group.sort_values('timestamp')
        feature_data = group[features].values
        labels = group['label_idx'].values

        # --- CHANGE HERE: Adjust window_size and step_size ---
        # window_size=30 at 30fps = 1 second of history
        # step_size determines how much overlap (1 = maximum overlap, 30 = no overlap)
        for i in range(0, len(feature_data) - window_size + 1, step_size):
            window = feature_data[i : i + window_size]
            
            # Label the sequence based on the MOST RECENT frame (the current state)
            target = labels[i + window_size - 1]
            
            X.append(window)
            y.append(target)

    return np.array(X), np.array(y)

# Execute conversion
file_name = 'final_training_set_grayscale.csv'
X, y = create_sequences(file_name, window_size=30, step_size=5)

# Save the 3D arrays for your training script
np.save('X_train_lstm_Grayscale.npy', X)
np.save('y_train_lstm_Grayscale.npy', y)

print(f"Data conversion complete.")
print(f"Features Array Shape: {X.shape}") # (Total Sequences, 30 Frames, 7 Features)
print(f"Labels Array Shape: {y.shape}")