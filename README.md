# 🤟 ASL Alphabet Recognition Using Computer Vision

## 📌 Project Overview

ASL Alphabet Recognition is a Computer Vision and Machine Learning project that recognizes American Sign Language (ASL) alphabet hand gestures using a webcam.

The system uses MediaPipe to detect 21 hand landmarks and extracts hand coordinates as features. A Random Forest Classifier is trained on the collected gesture data to predict the corresponding alphabet in real time.

## 🎯 Project Objectives

- Detect hand gestures using a webcam.
- Extract 21 hand landmarks using MediaPipe.
- Collect custom hand gesture datasets for alphabets A–Z.
- Train a Machine Learning model using Random Forest.
- Recognize ASL alphabet gestures in real time.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand landmark detection |
| Scikit-learn | Machine Learning model |
| Random Forest | Alphabet classification |
| Joblib | Saving and loading the trained model |

## ✨ Features

- Real-time hand detection.
- Detection of 21 hand landmarks.
- Custom dataset collection for A–Z.
- Hand coordinate feature extraction.
- Feature normalization.
- Random Forest model training.
- Real-time alphabet prediction.
- Prediction confidence display.

## 📂 Project Structure

```text
ASL-Alphabet-Recognition/
│
├── main.py
├── collect_data.py
├── train_model.py
├── recognize.py
│
├── hand_landmarker.task
├── requirements.txt
├── README.md
├── .gitignore
│
├── screenshots/
│
└── models/
```

## ⚙️ How It Works

### 1. Hand Detection
The `main.py` file uses OpenCV and MediaPipe to detect hands through the webcam and visualize hand landmarks.

### 2. Data Collection
The `collect_data.py` file collects hand gesture samples for different alphabets (A–Z).

- Press A–Z to select an alphabet.
- Press SPACE to pause collection.
- Press Q to quit.

The collected landmark features are stored in `gesture_data.csv`.

### 3. Model Training
The `train_model.py` file:

- Loads the collected dataset.
- Extracts 63 landmark features.
- Splits the dataset into training and testing sets.
- Trains a Random Forest Classifier.
- Evaluates the model using accuracy and a classification report.
- Saves the trained model as `letter_model.pkl`.

### 4. Alphabet Recognition
The `recognize.py` file loads the trained model and predicts the ASL alphabet from webcam input.

The predicted alphabet and confidence score are displayed on the screen.

## 📦 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/ASL-Alphabet-Recognition.git
```

### Step 2: Navigate to the Project Folder

```bash
cd ASL-Alphabet-Recognition
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the MediaPipe Model

Download the MediaPipe Hand Landmarker model (`hand_landmarker.task`) and place it in the root project directory.

## ▶️ Execution

Run the following files in order:

**1. Hand Detection**

```bash
python main.py
```

**2. Collect Gesture Data**

```bash
python collect_data.py
```

**3. Train the Model**

```bash
python train_model.py
```

**4. Recognize ASL Alphabets**

```bash
python recognize.py
```

## 🧠 Machine Learning Approach

- Algorithm: Random Forest Classifier
- Number of hand landmarks: 21
- Features per landmark: 3 (X, Y, Z)
- Total extracted features: 63
- Train-test split: 80:20
- Model evaluation: Accuracy and Classification Report

## 🚀 Future Enhancements

- Improve recognition performance with more training samples.
- Develop a graphical user interface.
- Extend recognition to complete words and sentences.
- Build a sign language communication application.

## 👩‍💻 Author

**Shubhangi Teke**

B.Tech – Computer Science and Engineering (AI & ML)

DKTE Society's Textile and Engineering Institute

---

⭐ If you find this project interesting, consider giving this repository a star!
