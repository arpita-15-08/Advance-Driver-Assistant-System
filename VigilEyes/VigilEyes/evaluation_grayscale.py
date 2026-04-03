import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

# Create results folder
results_folder = 'training_results'
os.makedirs(results_folder, exist_ok=True)

# Load the trained model
from tensorflow.keras.models import load_model
model = load_model('drowsiness_lstm_grayscale.h5')

# Load validation data
X_val = np.load('X_val_processed_grayscale.npy')
y_val = np.load('y_val_processed_grayscale.npy')

# For demonstration, split to get validation set (use same random_state as training)
from sklearn.model_selection import train_test_split
_, X_val, _, y_val = train_test_split(X_val, y_val, test_size=0.2, random_state=42, stratify=y_val)

# Get predictions
y_pred_probs = model.predict(X_val)
y_pred = np.argmax(y_pred_probs, axis=1)

# Class names
class_names = ['Normal', 'Yawning', 'Microsleep']

# ========== 1. CONFUSION MATRIX ==========
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_val, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - Drowsiness Detection', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(f'{results_folder}/confusion_matrix_grayscale.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Confusion matrix saved to {results_folder}/confusion_matrix_grayscale.png")

# ========== 2. CLASSIFICATION REPORT ==========
report = classification_report(y_val, y_pred, target_names=class_names, output_dict=True)

# Save as text file
with open(f'{results_folder}/classification_report_grayscale.txt', 'w') as f:
    f.write("=" * 60 + "\n")
    f.write("CLASSIFICATION REPORT - DROWSINESS DETECTION\n")
    f.write("=" * 60 + "\n\n")
    f.write(classification_report(y_val, y_pred, target_names=class_names))

# Visualize classification report
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['precision', 'recall', 'f1-score']
x = np.arange(len(class_names))
width = 0.25

for i, metric in enumerate(metrics):
    values = [report[class_name][metric] for class_name in class_names]
    ax.bar(x + i*width, values, width, label=metric.capitalize())

ax.set_xlabel('Classes', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Classification Metrics by Class', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(class_names)
ax.legend()
ax.set_ylim([0, 1.1])
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9)

plt.tight_layout()
plt.savefig(f'{results_folder}/classification_metrics_grayscale.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Classification report saved to {results_folder}/")

# ========== 3. TRAINING & VALIDATION CURVES ==========
# Note: You need to save history during training
# Add this in your training script: np.save('training_history.npy', history.history)

try:
    history_dict = np.load('training_history_grayscale.npy', allow_pickle=True).item()
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Accuracy
    axes[0].plot(history_dict['accuracy'], label='Training Accuracy', linewidth=2)
    axes[0].plot(history_dict['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Loss
    axes[1].plot(history_dict['loss'], label='Training Loss', linewidth=2)
    axes[1].plot(history_dict['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{results_folder}/training_validation_curves_grayscale.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Training curves saved to {results_folder}/training_validation_curves_grayscale.png")
    
except FileNotFoundError:
    print("⚠ Warning: 'training_history_grayscale.npy' not found.")
    print("   Add this line after model.fit() in your training script:")
    print("   np.save('training_history_grayscale.npy', history.history)")

# ========== 4. SUMMARY STATISTICS ==========
with open(f'{results_folder}/summary_statistics_grayscale.txt', 'w') as f:
    f.write("=" * 60 + "\n")
    f.write("MODEL PERFORMANCE SUMMARY\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Total Validation Samples: {len(y_val)}\n")
    f.write(f"Overall Accuracy: {report['accuracy']:.4f}\n")
    f.write(f"Macro Average Precision: {report['macro avg']['precision']:.4f}\n")
    f.write(f"Macro Average Recall: {report['macro avg']['recall']:.4f}\n")
    f.write(f"Macro Average F1-Score: {report['macro avg']['f1-score']:.4f}\n\n")
    
    f.write("Per-Class Performance:\n")
    f.write("-" * 60 + "\n")
    for class_name in class_names:
        f.write(f"\n{class_name}:\n")
        f.write(f"  Precision: {report[class_name]['precision']:.4f}\n")
        f.write(f"  Recall: {report[class_name]['recall']:.4f}\n")
        f.write(f"  F1-Score: {report[class_name]['f1-score']:.4f}\n")
        f.write(f"  Support: {int(report[class_name]['support'])}\n")

print(f"✓ Summary statistics saved to {results_folder}/summary_statistics_grayscale.txt")

print("\n" + "="*60)
print("ALL VISUALIZATIONS COMPLETED SUCCESSFULLY!")
print("="*60)
print(f"\nResults saved in folder: '{results_folder}/'")
print("\nGenerated files:")
print("  1. confusion_matrix_grayscale.png")
print("  2. classification_metrics_grayscale.png")
print("  3. classification_report_grayscale.txt")
print("  4. training_validation_curves_grayscale.png")
print("  5. summary_statistics_grayscale.txt")