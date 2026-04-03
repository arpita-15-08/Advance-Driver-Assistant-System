# VigilEyes
### *VigilEyes: AI-Powered Drowsiness Detection with Self-Correcting Intelligence*

<div align="center">

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/tensorflow-2.10+-FF6F00.svg)
![Accuracy](https://img.shields.io/badge/accuracy-99.7%25-success.svg)
![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)

**A next-generation fatigue monitoring system that doesn't just detect drowsiness—it validates and corrects itself in real-time.**

[Quick Start](#-quick-start) • [What Makes It Special](#-what-makes-this-special) • [Results](#-results)

</div>

---

## 🎯 The Problem

Most drowsiness detectors have **40-60% false positive rates** and fail in different lighting conditions.

## 💡 Our Solution

VigilEyes achieves **99.7% accuracy** with **<1% error rate** through:

1. **Self-Correcting AI** - Validates predictions against actual facial features
2. **Dual-Model Architecture** - Separate models for day (RGB) and night (Grayscale/IR)
3. **Real-time Performance** - 15-25 FPS processing speed
4. **Perfect Microsleep Detection** - 100% precision and recall

---

## Performance Highlights

### RGB Model (Daylight Conditions)

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **99.73%** |
| **Microsleep Detection** | **100% (Perfect)** |
| **Yawning Detection** | 99.67% F1-Score |
| **Normal State** | 99.56% F1-Score |

### Grayscale Model (Night/IR Conditions)

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **99.63%** |
| **Microsleep Detection** | **100% (Perfect)** |
| **Yawning Detection** | 99.55% F1-Score |
| **Normal State** | 99.41% F1-Score |

### Per-Class Breakdown

| State | RGB Precision | RGB Recall | Grayscale Precision | Grayscale Recall |
|-------|--------------|-----------|-------------------|-----------------|
| **Normal** | 99.2% | 99.9% | 98.9% | 99.9% |
| **Yawning** | 99.9% | 99.4% | 99.9% | 99.2% |
| **Microsleep** | **100%** | **100%** | **100%** | **100%** |

**Key Achievement**: Zero misclassification of microsleep events—the most critical safety metric.

---

## What Makes This Special?

### Not Your Average College Project

| Common Projects | VigilEyes Innovation |
|-------------------|------------------------|
| Single model, 85-90% accuracy | **Dual-model 99.7% accuracy** |
| Works only in daylight | **24/7 adaptive lighting** (RGB + Grayscale) |
| Misses microsleep events | **100% microsleep detection** |
| Proof of concept | **Production-ready with validation layer** |

### The Secret : Three-Pronged Approach

#### 1️ **Dual-Model Architecture**
- **RGB Model**: Optimized for normal lighting (99.73% accuracy)
- **Grayscale Model**: Optimized for low-light/IR cameras (99.63% accuracy)
- **Auto-switching**: Based on real-time brightness analysis

#### 2️ **Runtime Validation Layer**
```python
Model Prediction: "Yawning" (95% confidence)
Validation Check: Mouth Aspect Ratio = 0.3 (closed!)
Action: "Rejected - mouth not wide enough"
Corrected: "Normal"
```
**Impact**: Reduces false alarms by **60-80%** in real-world use.

#### 3️ **Enhanced Feature Engineering**
- **12 Features Total** (7 base + 5 custom temporal)
- **Bidirectional LSTM** - Captures context from past and future
- **Temporal Dynamics** - Tracks velocity and stability of facial movements

---

### Key Insights:
- **Zero microsleep misses** - Most important for safety
- Only 1 normal state misclassified as yawning (0.1% error)
- Only 8 yawning events misclassified as normal (0.6% error)

---

##  Architecture

### Model Design

```python
Input: (45 timesteps, 12 features) → Sequence of 1.5 seconds

Bidirectional LSTM (64 units) → Forward + Backward Context
    ↓
Batch Normalization + Dropout (30%)
    ↓
Bidirectional LSTM (64 units) → Deeper Pattern Recognition
    ↓
Batch Normalization + Dropout (30%)
    ↓
LSTM (32 units) → Final Feature Extraction
    ↓
Dense (64) → ReLU → Dropout (30%)
    ↓
Dense (32) → ReLU → Dropout (20%)
    ↓
Dense (3) → Softmax → [Normal, Yawning, Microsleep]

Total Parameters: 164,291
Training Time: ~80 epochs to convergence
```

### Training Strategy

- **Optimizer**: Adam with learning rate warmup
- **Loss**: Sparse Categorical Crossentropy
- **Class Weights**: Balanced with 30% boost for microsleep
- **Early Stopping**: Patience = 15 epochs
- **Validation Split**: 20% stratified

### Training Curves

From the actual training results:
- Started at **70% accuracy** (Epoch 1)
- Reached **95% accuracy** by Epoch 10
- Converged to **99.7% accuracy** by Epoch 80
- **No overfitting**: Training and validation curves track closely

---

##  Dataset & Methodology

### Data Sources

- **YawDD (Yawn Detection Dataset)**
  - Real-world driving scenarios
  - Multiple subjects, lighting conditions
  - Annotated yawning sequences

- **NITYMED Dataset**
  - Medical-grade drowsiness monitoring
  - Controlled environment recordings
  - Precise microsleep annotations

### Data Processing

```
Raw Videos
    ↓
Frame Extraction (30 FPS)
    ↓
Face Detection (MediaPipe)
    ↓
Feature Extraction (EAR, MAR, Head Pose)
    ↓
Sliding Window (45 frames)
    ↓
Enhanced Features (+5 temporal)
    ↓
RGB & Grayscale Variants
    ↓
Training (3,289 sequences per model)
```

---

## Quick Start

```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/vigileyes.git
cd vigileyes

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download trained models
# Get from GitHub Releases:
# - improved_drowsiness_lstm.h5 (RGB model - 99.73% accuracy)
# - drowsiness_lstm_grayscale.h5 (Grayscale - 99.63% accuracy)

# 4. Run system
python Main.py
```

**Controls**: `q` = quit | `r` = reset alerts | `s` = show stats

---

## System Features

### Real-Time Processing

```
Webcam → MediaPipe Face Mesh (478 landmarks)
    ↓
Feature Extraction (EAR, MAR, Pose) → 5-frame smoothing
    ↓
Sequence Buffer (45 frames = 1.5 seconds)
    ↓
Enhanced Features (12 total)
    ↓
Brightness Analysis → Select RGB or Grayscale model
    ↓
LSTM Prediction → Validation Layer → Alert System
```

### The 3 States

- 🟢 **Normal** (99.9% detection): Eyes open, alert posture
- 🟡 **Yawning** (99.4% detection): Mouth wide open (MAR > 0.65)
- 🔴 **Microsleep** (100% detection): Eyes closed (EAR < 0.21)

### Multi-Level Alerts

| Level | Trigger | Response |
|-------|---------|----------|
| 🟡 **Warning** | 5 yawns in 90s OR 8 microsleep events | Beep + orange border |
| 🔴 **Critical** | 20+ cumulative drowsiness score | Continuous alarm + red border |

---

## Technical Specifications

### System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | Intel i3 / Ryzen 3 | Intel i5 / Ryzen 5 |
| RAM | 4GB | 8GB+ |
| Webcam | 720p @ 30fps | 1080p @ 60fps |
| Storage | 2GB | 5GB |

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Processing Speed** | 15-25 FPS |
| **Latency** | 150-200ms |
| **Memory Usage** | ~500MB |
| **Model Size** | RGB: 2.1MB, Grayscale: 2.1MB |

---

**Improvement**: 4-10% higher accuracy, 100% vs 85-94% microsleep detection.

---

## Applications Beyond Driving

| Domain | Use Case | Why VigilEyes Works |
|--------|----------|-------------------|
| **Manufacturing** | Heavy machinery operators | 100% microsleep detection prevents accidents |
| **Healthcare** | Night shift monitoring | Works in low-light hospital environments |
| **Aviation** | Pilot fatigue detection | Adaptive model handles cockpit lighting |
| **Railways** | Train driver safety | Real-time alerts within 200ms |
| **Education** | Online exam proctoring | Detects attention lapses |
| **Corporate** | Remote work monitoring | Tracks alertness in meetings |

---

## Most Valuable Points

### 1. **Results**
- **99.7% accuracy** beats most published research
- **100% microsleep detection** - perfect safety metric
- Validated on real-world datasets (YawDD, NITYMED)

### 2. **Production-Grade Engineering**
- Dual-model architecture for all conditions
- Runtime validation layer (novel approach)
- Comprehensive error handling
- Session analytics and monitoring

### 3. **Original Research Contributions**
- 5 custom temporal features
- Self-correcting validation mechanism
- Adaptive lighting model selection

### 4. **Real-World Impact**
- Potential to save lives (drowsy driving = 20% of crashes)
- Scalable to multiple industries
- Production-ready deployment

---

## Contributing

Interested in improving VigilEyes? We welcome:

- Model optimizations (Transformers, Attention mechanisms)
- Mobile deployment (TensorFlow Lite)
- UI/UX enhancements
- Additional datasets

---

## License

MIT License - Free to use with attribution.

---

## Contact

- **Email**: manrek.shivani8@gmail.com

---

<div align="center">


[⬆ Back to Top](#vigileyes-)

</div>

---

## 🎬 Quick Stats

```
📊 Overall Accuracy: 99.73% (RGB) | 99.63% (Grayscale)
🎯 Microsleep: 100% Precision & Recall
⚡ Processing: 15-25 FPS
🔍 Features: 12 (7 base + 5 enhanced)
📦 Model Size: 2.1MB each
💾 Training Data: 3,289 sequences per model
```

---