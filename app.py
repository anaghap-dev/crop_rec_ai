from flask import Flask, render_template, request, send_file, jsonify
import joblib
import numpy as np
import re
from functools import wraps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
import datetime
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model and encoder
model = None
label_encoder = None

def train_or_load_model():
    """
    Train a new model or load existing one if available
    """
    global model, label_encoder

    model_path = "model/rf_model.pkl"

    encoder_path = "model/label_encoder.pkl"

    
    # Try to load existing model
    if os.path.exists(model_path) and os.path.exists(encoder_path):
        try:
            model = joblib.load(model_path)
            label_encoder = joblib.load(encoder_path)
            print("Loaded existing model and encoder")
            return
        except Exception as e:
            print(f"Error loading model: {e}. Training new model...")
    
    # Train a new model if not found or loading failed
    try:
        # Load the Dataset
        import pandas as pd
        df = pd.read_csv("Crop_recommendation.csv")
        
        # Explore the dataset
        print("Dataset preview:")
        print(df.head())
        print("\nUnique crops in dataset:")
        print(df['label'].unique())
        
        # Encode the target labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(df['label'])
        
        # Separate features (X) and target variable (y)
        X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
        y = y_encoded
        
        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train the Random Forest Model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions on the test set and check accuracy
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f'\nModel Accuracy: {accuracy:.2f}')
        
        # Save the model and encoder for future use
        joblib.dump(model, model_path)
        joblib.dump(label_encoder, encoder_path)
        print("Model trained and saved successfully")
        
    except Exception as e:
        print(f"Error training model: {e}")
        raise e

# Initialize the model when the app starts
train_or_load_model()

# Input validation helper functions
def validate_required_fields(required_fields):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            for field in required_fields:
                if field not in request.form or not request.form[field].strip():
                    return jsonify({'error': f'Missing required field: {field}'}), 400
            return f(*args, **kwargs)
        return decorated_function
    return decorator

def sanitize_numeric_input(value, min_val=None, max_val=None, field_name=""):
    """Sanitize and validate numeric input"""
    try:
        # Remove any non-numeric characters except decimal point and minus
        cleaned = re.sub(r'[^0-9.-]', '', str(value))
        num_value = float(cleaned)
        
        if min_val is not None and num_value < min_val:
            raise ValueError(f"{field_name} must be at least {min_val}")
        if max_val is not None and num_value > max_val:
            raise ValueError(f"{field_name} must be at most {max_val}")
            
        return num_value
    except ValueError as e:
        raise ValueError(f"Invalid {field_name}: {str(e)}")

def sanitize_input(text, max_length=255):
    """Sanitize text input"""
    if not isinstance(text, str):
        return ""
    return text.strip()[:max_length]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
@validate_required_fields(['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
def predict():
    try:
        # Sanitize and validate all numeric inputs
        data = [
            sanitize_numeric_input(request.form['N'], 0, 200, "Nitrogen (N)"),
            sanitize_numeric_input(request.form['P'], 0, 200, "Phosphorus (P)"),
            sanitize_numeric_input(request.form['K'], 0, 200, "Potassium (K)"),
            sanitize_numeric_input(request.form['temperature'], -50, 100, "Temperature"),
            sanitize_numeric_input(request.form['humidity'], 0, 100, "Humidity"),
            sanitize_numeric_input(request.form['ph'], 0, 14, "pH"),
            sanitize_numeric_input(request.form['rainfall'], 0, 1000, "Rainfall")
        ]
        
        input_params = {
            'N': str(data[0]),
            'P': str(data[1]),
            'K': str(data[2]),
            'temperature': str(data[3]),
            'humidity': str(data[4]),
            'ph': str(data[5]),
            'rainfall': str(data[6])
        }
        
        # Make prediction
        prediction_num = model.predict([data])[0]
        prediction_label = label_encoder.inverse_transform([prediction_num])[0]
        
        # Get confidence scores
        probabilities = model.predict_proba([data])[0]
        max_confidence = np.max(probabilities) * 100
        
        # Get top 3 alternatives if confidence is low
        alternatives = []
        if max_confidence < 75:
            top_3_indices = np.argsort(probabilities)[-3:][::-1]
            top_3_crops = label_encoder.inverse_transform(top_3_indices)
            top_3_conf = probabilities[top_3_indices] * 100
            alternatives = list(zip(top_3_crops, top_3_conf))
        
        return render_template('result.html', 
                              crop=prediction_label, 
                              params=input_params,
                              confidence=max_confidence,
                              alternatives=alternatives)
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': 'Prediction failed'}), 500

# PDF download route
@app.route('/download_report', methods=['POST'])
@validate_required_fields(['crop', 'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'confidence'])
def download_report():
    try:
        # Sanitize inputs
        crop = sanitize_input(request.form['crop'], 100)
        confidence = sanitize_numeric_input(request.form['confidence'], 0, 100, "Confidence")
        
        params = {
            'N': str(sanitize_numeric_input(request.form['N'], 0, 200, "Nitrogen")),
            'P': str(sanitize_numeric_input(request.form['P'], 0, 200, "Phosphorus")),
            'K': str(sanitize_numeric_input(request.form['K'], 0, 200, "Potassium")),
            'temperature': str(sanitize_numeric_input(request.form['temperature'], -50, 100, "Temperature")),
            'humidity': str(sanitize_numeric_input(request.form['humidity'], 0, 100, "Humidity")),
            'ph': str(sanitize_numeric_input(request.form['ph'], 0, 14, "pH")),
            'rainfall': str(sanitize_numeric_input(request.form['rainfall'], 0, 1000, "Rainfall"))
        }
        
        # Get alternatives if provided
        alternatives = []
        if 'alternatives' in request.form and request.form['alternatives']:
            try:
                alt_data = request.form['alternatives'].split('|')
                for i in range(0, len(alt_data), 2):
                    if i+1 < len(alt_data):
                        crop_name = sanitize_input(alt_data[i])
                        crop_conf = sanitize_numeric_input(alt_data[i+1], 0, 100, "Alternative confidence")
                        alternatives.append((crop_name, crop_conf))
            except:
                pass
        
        buffer = BytesIO()
        p = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4
        
        # Logo/Header
        p.setFont('Helvetica-Bold', 18)
        p.drawString(50, height - 60, "AgriTech Crop Recommendation Report")
        
        # Date & Time
        p.setFont('Helvetica', 10)
        p.drawString(50, height - 80, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Input Parameters
        p.setFont('Helvetica-Bold', 12)
        p.drawString(50, height - 120, "Input Parameters:")
        p.setFont('Helvetica', 11)
        y = height - 140
        for k, v in params.items():
            p.drawString(70, y, f"{k}: {v}")
            y -= 18
            
        # Prediction Result
        p.setFont('Helvetica-Bold', 12)
        p.drawString(50, y - 10, "Prediction Result:")
        p.setFont('Helvetica', 13)
        p.drawString(70, y - 30, f"Recommended Crop: {crop}")
        p.setFont('Helvetica', 12)
        p.drawString(70, y - 50, f"Confidence Level: {confidence:.2f}%")
        
        # Add alternatives if available
        if alternatives:
            p.setFont('Helvetica-Bold', 12)
            p.drawString(50, y - 80, "Alternative Crops:")
            p.setFont('Helvetica', 11)
            alt_y = y - 100
            for alt_crop, alt_conf in alternatives:
                p.drawString(70, alt_y, f"{alt_crop}: {alt_conf:.2f}%")
                alt_y -= 18
        
        p.showPage()
        p.save()
        buffer.seek(0)
        
        return send_file(buffer, as_attachment=True, download_name="crop_recommendation_report.pdf", mimetype='application/pdf')
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.error(f"PDF generation error: {str(e)}")
        return jsonify({'error': 'Failed to generate PDF'}), 500

# Global error handlers
@app.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad request'}), 400

@app.errorhandler(500)
def internal_error(error):
    app.logger.error(f"Internal error: {str(error)}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5501)