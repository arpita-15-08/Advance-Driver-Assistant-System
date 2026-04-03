# VigilEyes: Attention Lapse Detection Using Multi-Modal Temporal Features for Drivers 

**VigilEyes** is a proactive, real-time **Advanced Driver Assistance System (ADAS)** designed to prevent road accidents by detecting driver fatigue and attention lapses[cite: 18, 26]. [cite_start]Unlike traditional systems that rely on static "snapshots," VigilEyes utilizes **Multi-Modal Temporal Features** and **LSTM networks** to analyze driver behavior as a continuous sequence.

---

##  Key Features

* **High-Precision Temporal Classification:** Develops an LSTM-based framework achieving over 95% accuracy in distinguishing between natural blinks, prolonged yawning, and actual microsleep events by examining 30-to-45 frame sequences.
* **Adaptive Environmental Resilience:** Implements an automatic dual-stream processing method that shifts between RGB and Grayscale models based on cabin light levels to ensure consistent tracking in bright daylight and complete darkness.
* **Multi-Modal Feature Fusion:** Integrates geometric ratios (EAR and MAR) with head position changes (Pitch, Yaw, and Roll) to recognize "Head-Drop" situations, reducing false-positives by 20%.
* **Latency-Optimized Response:** Guaranteed response time of under 100 milliseconds from detection to alert triggering.
* **Tiered Intervention Logic:** A two-stage system escalating from a non-intrusive Level-1 alert chime to a Level-2 emergency siren.

---

##  Tech Stack

* **Language:** Python 3.12.
* **Deep Learning:** TensorFlow & Keras for Stacked LSTM architecture.
* **Computer Vision:** MediaPipe Face Mesh (Google) and OpenCV.
* **Data Engineering:** NumPy and Pandas for 12-dimensional feature vector management.
* **Deployment Hardware:** Designed for Raspberry Pi or NVIDIA Jetson platforms.

---

##  Dataset & Methodology

* **Hybrid Dataset:** Comprises 209,616 frames categorized into Normal Driving, Sustained Yawning, and Microsleep/Fatigue.
* **Data Sources:** Utilizes **YawDD** for diverse yawning patterns [cite: 105] [cite_start]and **NITYMED** for high-quality microsleep sequences.
***Feature Engineering:** Calculates a 12-dimensional vector per frame, including EAR/MAR velocity, head pose (Pitch, Yaw, Roll), and temporal correlations.
* **Model Architecture:** Two stacked LSTM layers (64 units each) with Dropout layers (0.2) to prevent overfitting.

---

##  System Architecture

1. **Input:** Live Camera / Video Stream[cite: 109].
2. **Luminosity Sensing:** Automatically selects between RGB or Grayscale/IR Pre-processing.
3. **Landmark Extraction:** MediaPipe generates sub-millimeter precision facial landmarks.
4. **Temporal Analysis:** LSTM processes a sliding window buffer of 30-45 frames.
5. **Classification & Alert:** Categorizes state and triggers the Tiered Alert System if necessary.
