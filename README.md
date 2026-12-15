🚗 Vehicle Intelligence Platform
Multi-Modal AI System for Automated Vehicle Inspection & Service Record Generation
An AI-powered vehicle inspection platform that combines Computer Vision, Natural Language Processing, and structured vehicle metadata to automate vehicle analysis and service record generation.

The system analyzes vehicle images, detects visible damage, understands customer requests, and generates structured vehicle service records.

📌 Project Overview
The Vehicle Intelligence Platform is designed to automate the vehicle inspection process at automobile service centers.

It accepts three primary inputs:

Vehicle Image: CCTV images or uploaded vehicle photographs.
Customer Request: Text describing the customer's problem or service requirements.
Vehicle Metadata: Vehicle make, model, and other available information.
The system processes these inputs and generates a structured vehicle service record.

✨ Key Features
🚘 Vehicle Detection: Detects vehicles such as cars, motorcycles, buses, trucks, and bicycles using YOLOv8.
🔍 Vehicle Damage Detection: Identifies visible vehicle damage such as dents, scratches, and other trained damage categories.
🧠 Customer Intent Detection: Analyzes customer messages to identify service-related intent.
📊 Vehicle Metadata Processing: Processes vehicle information such as make and model.
🔗 Multi-Modal AI Integration: Combines image analysis, customer text, and vehicle metadata.
⚡ REST API: Provides vehicle analysis through FastAPI.
🖥️ Interactive Dashboard: Provides an easy-to-use interface using Streamlit.
📄 Service Record Generation: Generates structured JSON output.
📥 JSON Export: Allows users to download generated service records.


🏗️ System Architecture

text
          Vehicle Image
                |
                v
       Vehicle Detection
             YOLOv8
                |
                v
        Damage Detection
          Trained YOLO
                |
                |
Customer Text  |  Vehicle Metadata
      |         |         |
      v         |         v
 Intent Detection       Metadata
      |                  Processing
      |                    |
      +---------+----------+
                |
                v
       Multi-Modal Integration
                |
                v
          FastAPI Backend
                |
                v
       Vehicle Service Record
                |
                v
         Streamlit Dashboard
                |
                v
          JSON Export


🛠️ Technology Stack

Category	Technology
Programming Language	Python
Computer Vision	OpenCV, YOLOv8 / Ultralytics
Deep Learning	PyTorch
Natural Language Processing	NLP, Scikit-learn
Backend	FastAPI
Frontend	Streamlit
Data Processing	Pandas, NumPy
Model Storage	Pickle, PyTorch
API Testing	Swagger UI
Version Control	Git & GitHub


📂 Project Structure

text
VEHICLE-INTELLIGENCE-PLATFORM/
│
├── app/
│   ├── __pycache__/
│   ├── main.py
│   └── vehicle_detection.py
│
├── datasets/
│   ├── damage_yolo/
│   └── other datasets/
│
├── models/
│   ├── intent_classifier/
│   │   ├── intent_model.pkl
│   │   └── intent_model_v2.pkl
│   │
│   └── vehicle_intent/
│       └── vehicle_intent_model.pkl
│
├── runs/
│   └── detect/
│       └── runs/
│           └── damage_detection/
│               └── vehicle_damage_model/
│                   └── weights/
│                       ├── best.pt
│                       └── last.pt
│
├── app.py
├── main.py
├── train_damage.py
├── train_intent.py
├── test_vehicle.py
├── intent_detector.py
├── metadata_processor.py
├── requirements.txt
└── README.md


⚙️ Installation & Setup

1. Clone the Repository
git clone https://github.com/mahimimistry2006-cell/vehicle-intelligence-platform.git

2. Navigate to Project Directory
cd vehicle-intelligence-platform

3. Create a Virtual Environment
python -m venv venv

4. Activate Virtual Environment
venv\Scripts\activate

5. Install Dependencies
pip install -r requirements.txt

6. Start FastAPI Backend
uvicorn main:app --reload

Backend URL:
http://127.0.0.1:8000

API Documentation:
http://127.0.0.1:8000/docs


7. Start Streamlit Frontend

Open another terminal:
streamlit run app.py

The application will be available at:
http://localhost:8501


🧪 Model Training

Vehicle Detection
The project uses a pretrained YOLOv8 Nano model for detecting common vehicle categories.

Vehicle Damage Detection
A YOLO11 Nano model is trained using a vehicle damage detection dataset.

Training configuration:

Epochs: 100
Image Size: 640
Batch Size: 8
Optimizer: AdamW
Learning Rate: 0.001


Deployment

The application is intended to be deployed using:

Frontend: Streamlit Community Cloud
Backend: Render
Source Code: GitHub
Deployment URLs will be added after successful deployment and integration testing.

🔮 Future Enhancements

Vehicle make and model recognition.
Improved vehicle classification for SUV, Sedan, Hatchback, and other subcategories.
Real-time CCTV stream processing.
Improved damage localization and severity estimation.
LLM-based customer conversation understanding.
Database integration for service record storage.
Automated insurance claim assistance.
Advanced multi-modal reasoning.


👩‍💻 Author
Mahima

Vehicle Intelligence Platform

Developed as a multi-modal AI project integrating Computer Vision, NLP, and Data Engineering.

📄 License
This project is developed for educational and demonstration purposes.