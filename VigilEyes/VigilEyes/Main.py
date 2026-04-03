import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from pygame import mixer
from collections import deque
import os

# --- Resource Paths ---
MODEL_RGB_PATH = 'improved_drowsiness_lstm.h5'
MODEL_GRAY_PATH = 'drowsiness_lstm_grayscale.h5'
L1_SOUND = 'level_1.mp3'
L2_SOUND = 'level_above.mp3'

class VigilEyesSystem:
    def __init__(self):
        # 1. System Constants
        self.WINDOW_SIZE = 45
        self.BRIGHTNESS_THRESHOLD = 60
        self.EAR_THRESHOLD = 0.21
        self.MAR_THRESHOLD = 0.65
        
        # 2. State Variables (Initialized to Zero)
        self.frame_buffer = deque(maxlen=self.WINDOW_SIZE)
        self.drowsiness_score = 0
        self.yawn_count = 0
        self.current_state = "Initializing..."
        self.current_mode = "RGB"
        self.current_ear = 0.0
        self.current_mar = 0.0
        
        # 3. Audio Setup
        mixer.init()
        self.chan1 = mixer.Channel(0)
        self.chan2 = mixer.Channel(1)
        # Check if files exist before loading to prevent crashes
        self.sound_l1 = mixer.Sound(L1_SOUND) if os.path.exists(L1_SOUND) else None
        self.sound_l2 = mixer.Sound(L2_SOUND) if os.path.exists(L2_SOUND) else None

        # 4. AI Models & MediaPipe
        self.model_rgb = load_model(MODEL_RGB_PATH)
        self.model_gray = load_model(MODEL_GRAY_PATH)
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

    # --- Feature Extraction Methods ---
    def calculate_ear(self, landmarks):
        def eye_ratio(indices):
            v1 = np.linalg.norm(np.array([landmarks[indices[1]].x, landmarks[indices[1]].y]) - 
                                np.array([landmarks[indices[5]].x, landmarks[indices[5]].y]))
            v2 = np.linalg.norm(np.array([landmarks[indices[2]].x, landmarks[indices[2]].y]) - 
                                np.array([landmarks[indices[4]].x, landmarks[indices[4]].y]))
            h = np.linalg.norm(np.array([landmarks[indices[0]].x, landmarks[indices[0]].y]) - 
                               np.array([landmarks[indices[3]].x, landmarks[indices[3]].y]))
            return (v1 + v2) / (2.0 * h) if h > 0 else 0
        return (eye_ratio([362, 385, 387, 263, 373, 380]) + eye_ratio([33, 160, 158, 133, 153, 144])) / 2.0

    def calculate_mar(self, landmarks):
        # Fix: Use inner lips (13 upper, 14 lower) instead of outer lips (0, 17) for vertical distance
        v = np.linalg.norm(np.array([landmarks[13].x, landmarks[13].y]) - np.array([landmarks[14].x, landmarks[14].y]))
        h = np.linalg.norm(np.array([landmarks[61].x, landmarks[61].y]) - np.array([landmarks[291].x, landmarks[291].y]))
        return v / h if h > 0 else 0

    def calculate_pose(self, landmarks):
        pitch = (landmarks[1].y - landmarks[152].y) * 100
        yaw = (landmarks[1].x - 0.5) * 100
        roll = np.arctan2(landmarks[263].y - landmarks[33].y, landmarks[263].x - landmarks[33].x) * 180 / np.pi
        return pitch, yaw, roll

    def get_enhanced_features(self, seq):
        enhanced = np.zeros((45, 12))
        enhanced[:, :7] = seq
        for i in range(1, 45):
            enhanced[i, 7] = seq[i, 1] * (1 - seq[i, 0]) # Correlation
            enhanced[i, 8] = seq[i, 0] - seq[i-1, 0]     # EAR Velocity
            enhanced[i, 9] = seq[i, 1] - seq[i-1, 1]     # MAR Velocity
            enhanced[i, 10] = np.std(seq[max(0, i-5):i+1, 0]) # Stability
            enhanced[i, 11] = np.sum(seq[:i+1, 0] < self.EAR_THRESHOLD) # Cumulative
        return enhanced

    # --- Main Execution ---
    def run(self):
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # A. Adaptive Switching
            gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray_img)
            active_model = self.model_gray if brightness < self.BRIGHTNESS_THRESHOLD else self.model_rgb
            self.current_mode = "Night/IR" if brightness < self.BRIGHTNESS_THRESHOLD else "Day/RGB"

            # B. Landmark Extraction
            results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                feat = [self.calculate_ear(lm), self.calculate_mar(lm), *self.calculate_pose(lm), 0.0, 0.0]
                self.frame_buffer.append(feat)
                self.current_ear = feat[0]
                self.current_mar = feat[1]
                
                # C. Prediction & Alarm Logic
                if len(self.frame_buffer) == self.WINDOW_SIZE:
                    seq = np.array(list(self.frame_buffer))
                    model_input = self.get_enhanced_features(seq).reshape(1, 45, 12)
                    
                    # Optimization: Use direct call instead of .predict() to avoid lag
                    pred = active_model(model_input, training=False).numpy()[0]
                    state = np.argmax(pred)
                    confidence = float(pred[state])
                    
                    # Bidirectional Validation Overrides (Safety Net against biased models)
                    if feat[0] < self.EAR_THRESHOLD:
                        state = 2 # Force microsleep if eyes are truly closed
                        confidence = 1.0
                    elif feat[1] > self.MAR_THRESHOLD:
                        state = 1 # Force yawning if mouth is truly wide open
                        confidence = 1.0
                    elif state == 2 and feat[0] > 0.25: 
                        state = 0
                        confidence = 1.0 # Assumed 100% normal since overridden
                    elif state == 1 and feat[1] < 0.45: 
                        state = 0
                        confidence = 1.0
                    
                    self.update_alerts(state, confidence)
            else:
                self.current_state = "No Face Detected"
                # If no face is detected, we freeze, but should still decay alarms naturally
                self.drowsiness_score = max(0, self.drowsiness_score - 1)
                if self.drowsiness_score <= 30 and self.chan2.get_busy():
                    self.chan2.stop()
                if self.drowsiness_score <= 10 and self.chan1.get_busy():
                    self.chan1.stop()

            # D. UI Rendering (Always Runs)
            self.draw_ui(frame, brightness)
            cv2.imshow('VigilEyes Monitoring', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        cap.release()
        cv2.destroyAllWindows()

    def update_alerts(self, state, confidence):
        labels = ["Normal", "Yawning", "Microsleep"]
        self.current_state = f"{labels[state]} ({confidence:.1%})"

        if state == 2: # Microsleep
            self.drowsiness_score += 2 # Accumulate faster
            
            if self.drowsiness_score > 30 and self.sound_l2: # High Alert
                if not self.chan2.get_busy(): 
                    self.chan1.stop()
                    self.chan2.play(self.sound_l2, loops=-1)
            elif self.drowsiness_score > 10 and self.sound_l1: # Level 1 Alert
                if not self.chan1.get_busy() and not self.chan2.get_busy(): 
                    self.chan1.play(self.sound_l1)
        else:
            # Automatic Reset/Decay
            self.drowsiness_score = max(0, self.drowsiness_score - 1)
            
            # Immediately stop higher level alarms when they cross below thresholds
            if self.drowsiness_score <= 30 and self.chan2.get_busy():
                self.chan2.stop()
            if self.drowsiness_score <= 10 and self.chan1.get_busy():
                self.chan1.stop()

    def draw_ui(self, frame, brightness):
        # Dynamic Color Logic
        color = (0, 255, 0)
        if self.drowsiness_score > 30: color = (0, 0, 255)
        elif self.drowsiness_score > 10: color = (0, 165, 2 55)

        # Draw UI Overlay
        cv2.putText(frame, f"STATUS: {self.current_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"SCORE: {self.drowsiness_score}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"MODE: {self.current_mode}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(frame, f"EAR: {self.current_ear:.2f} | MAR: {self.current_mar:.2f}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
        
        if color != (0, 255, 0):
            cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), color, 15)

if __name__ == "__main__":
    VigilEyesSystem().run()