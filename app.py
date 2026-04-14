from flask import Flask, request, render_template, url_for, jsonify
import base64
import json
from datetime import datetime
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
import numpy as np
from PIL import Image
import io
from dotenv import load_dotenv

app = Flask(__name__)

# Load the trained CNN model
model_path = 'engagenet_model_mobile.keras'  # Use the MobileNetV2 native Keras model first
if not os.path.exists(model_path):
    model_path = 'engagenet_model_trained.h5'
    if not os.path.exists(model_path):
        model_path = 'engagenet_model_fixed.h5'
        if not os.path.exists(model_path):
            model_path = 'engagenet_model.h5'
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found. Please ensure the model is trained and saved.")

try:
    model = tf.keras.models.load_model(model_path, compile=False)
except Exception as e:
    print(f"Warning: Could not load model with compile=False: {e}")
    model = tf.keras.models.load_model(model_path)

print(f"EngageNet Model loaded successfully from {model_path}!")

# Detect whether the loaded model already includes MobileNet preprocessing
model_uses_mobile_preprocessing = model_path.endswith('mobile.keras') or model_path.endswith('mobile.h5')

# Class names for predictions
class_names = ['Looking Away', 'bored', 'confused', 'drowsy', 'frustrated']

HISTORY_FILE = 'predictions_history.json'

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=4)

def preprocess_image(image):
    image = image.convert('RGB')
    image = image.resize((224, 224))
    image_array = np.array(image)
    if not model_uses_mobile_preprocessing:
        image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

def predict_image_data(image):
    processed_image = preprocess_image(image)
    pred = model.predict(processed_image, verbose=0)[0]
    class_idx = np.argmax(pred)
    prediction = class_names[class_idx]
    confidence = float(pred[class_idx])
    print(f"Prediction: {prediction} (Confidence: {confidence:.2%})")
    return prediction, confidence

def predict_engagement(image_path):
    try:
        image = Image.open(image_path)
        return predict_image_data(image)
    except Exception as e:
        print(f"Prediction error: {e}")
        return 'Looking Away', 0.5

def predict_image_bytes(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        return predict_image_data(image)
    except Exception as e:
        print(f"Prediction error: {e}")
        return 'Looking Away', 0.5

def generate_feedback(prediction):
    feedback_map = {
        'Looking Away': 'The student is looking away. Try to regain their attention by calling their name or asking a question.',
        'bored': 'The student appears bored. Make the lesson more interactive or change the pace.',
        'confused': 'The student seems confused. Provide additional explanation or examples.',
        'drowsy': 'The student looks drowsy. Suggest a short break or ensure they are well-rested.',
        'frustrated': 'The student appears frustrated. Offer help or simplify the task.'
    }
    next_action_map = {
        'Looking Away': 'Refocus the student with a direct question and keep lessons visually engaging.',
        'bored': 'Add interactive elements or present a short challenge to re-engage the student.',
        'confused': 'Pause and re-teach the concept with a simple example or analogy.',
        'drowsy': 'Suggest a brief stretch break or a quick energizing activity.',
        'frustrated': 'Simplify the task and provide supportive guidance to reduce stress.'
    }
    return feedback_map.get(prediction, 'Unable to generate feedback.'), next_action_map.get(prediction, 'Review the prediction and take corrective action.')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    image_url = None
    feedback = None
    
    if request.method == 'POST':
        file = request.files['file']
        if file:
            image_path = 'static/uploaded_image.png'
            os.makedirs('static', exist_ok=True)
            file.save(image_path)
            image_url = url_for('static', filename='uploaded_image.png')
            
            prediction, confidence = predict_engagement(image_path)
            feedback, next_steps = generate_feedback(prediction)
            
            history = load_history()
            history.append({
                'timestamp': datetime.now().isoformat(),
                'prediction': prediction,
                'confidence': confidence,
                'feedback': feedback,
                'next_steps': next_steps,
                'image_path': image_path
            })
            save_history(history)
    
    return render_template('index.html', prediction=prediction, confidence=confidence, image_url=image_url, feedback=feedback, next_steps=next_steps if 'next_steps' in locals() else None)

@app.route('/dashboard')
def dashboard():
    history_data = load_history()
    total = len(history_data)
    alert_message = None
    trending_issue = None
    if total > 0:
        predictions = [h['prediction'] for h in history_data]
        looking_away = predictions.count('Looking Away')
        bored = predictions.count('bored')
        confused = predictions.count('confused')
        drowsy = predictions.count('drowsy')
        frustrated = predictions.count('frustrated')
        avg_confidence = sum(h['confidence'] for h in history_data) / total
        disengaged_count = bored + confused + drowsy + frustrated + looking_away
        disengaged_ratio = disengaged_count / total
        if disengaged_ratio >= 0.6:
            alert_message = 'Alert: High overall disengagement detected. Consider adjusting lesson pacing or adding interactive content.'
        top_issue = max(
            [('Looking Away', looking_away), ('bored', bored), ('confused', confused), ('drowsy', drowsy), ('frustrated', frustrated)],
            key=lambda x: x[1]
        )
        if top_issue[1] > 0:
            trending_issue = f"Trending issue: {top_issue[0]} is the most common prediction right now."
    else:
        looking_away = bored = confused = drowsy = frustrated = avg_confidence = 0
    
    return render_template('dashboard.html', 
                         total=total, 
                         looking_away=looking_away,
                         bored=bored,
                         confused=confused,
                         drowsy=drowsy,
                         frustrated=frustrated,
                         avg_confidence=avg_confidence,
                         alert_message=alert_message,
                         trending_issue=trending_issue)

@app.route('/history')
def history():
    history_data = load_history()
    categories = ['Looking Away', 'bored', 'confused', 'drowsy', 'frustrated']
    category_filter = request.args.get('category', '')
    sort_by = request.args.get('sort_by', 'timestamp')
    order = request.args.get('order', 'desc')
    search = request.args.get('search', '').lower().strip()
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')
    min_confidence = request.args.get('min_confidence', '')

    filtered_history = history_data
    if category_filter:
        filtered_history = [item for item in filtered_history if item['prediction'] == category_filter]
    if search:
        filtered_history = [item for item in filtered_history if search in item['prediction'].lower() or search in item['feedback'].lower() or search in item['timestamp'].lower()]
    if start_date:
        filtered_history = [item for item in filtered_history if item['timestamp'][:10] >= start_date]
    if end_date:
        filtered_history = [item for item in filtered_history if item['timestamp'][:10] <= end_date]
    if min_confidence:
        try:
            threshold = float(min_confidence) / 100.0
            filtered_history = [item for item in filtered_history if item['confidence'] >= threshold]
        except ValueError:
            pass

    if sort_by == 'confidence':
        filtered_history.sort(key=lambda x: x['confidence'], reverse=(order == 'desc'))
    elif sort_by == 'prediction':
        filtered_history.sort(key=lambda x: x['prediction'], reverse=(order == 'desc'))
    else:
        filtered_history.sort(key=lambda x: x['timestamp'], reverse=(order == 'desc'))

    return render_template('history.html', history=filtered_history, categories=categories, category_filter=category_filter, sort_by=sort_by, order=order, search=search, start_date=start_date, end_date=end_date, min_confidence=min_confidence)

@app.route('/batch', methods=['GET', 'POST'])
def batch():
    results = []
    stats = {}
    conclusion = ""
    
    if request.method == 'POST':
        # Get uploaded files
        files = request.files.getlist('files')
        if not files or files[0].filename == '':
            return render_template('batch.html', results=[], stats={}, conclusion="", error='No files selected')
        
        os.makedirs('static', exist_ok=True)
        
        # Initialize stats
        for cls in class_names:
            stats[cls] = 0
        
        # Process each file
        for file in files:
            if file and file.filename.endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                try:
                    # Save temporarily
                    image_path = os.path.join('static', f"batch_{len(results)}_{file.filename}")
                    file.save(image_path)
                    
                    # Predict
                    prediction, confidence = predict_engagement(image_path)
                    feedback, next_steps = generate_feedback(prediction)
                    
                    # Update stats
                    stats[prediction] += 1
                    
                    # Add to results
                    results.append({
                        'filename': file.filename,
                        'prediction': prediction,
                        'confidence': confidence,
                        'feedback': feedback,
                        'next_steps': next_steps
                    })
                    
                    # Save to history
                    history = load_history()
                    history.append({
                        'timestamp': datetime.now().isoformat(),
                        'prediction': prediction,
                        'confidence': confidence,
                        'feedback': feedback,
                        'next_steps': next_steps,
                        'image_path': image_path
                    })
                    save_history(history)
                except Exception as e:
                    results.append({
                        'filename': file.filename,
                        'error': str(e)
                    })
        
        # Generate conclusion
        if results:
            total = len(results)
            total_errors = sum(1 for r in results if 'error' in r)
            total_successful = total - total_errors
            
            if total_successful > 0:
                # Find most common prediction
                most_common = max(stats, key=stats.get) if any(stats.values()) else "Unknown"
                most_common_count = stats.get(most_common, 0)
                
                # Calculate percentages
                engaged_count = stats.get('frustrated', 0) + stats.get('confused', 0) + stats.get('drowsy', 0)
                disengaged_count = stats.get('bored', 0) + stats.get('Looking Away', 0)
                engagement_percentage = (engaged_count / total_successful * 100) if total_successful > 0 else 0
                
                conclusion = f"Batch Analysis Summary: Processed {total_successful} images successfully. "
                conclusion += f"Most common state: {most_common} ({most_common_count} occurrences). "
                conclusion += f"Overall engagement level: {engagement_percentage:.1f}% (mostly engaged students). "
                
                if disengaged_count > total_successful * 0.5:
                    conclusion += "Recommendation: Consider reviewing teaching methods or checking student well-being."
                elif engagement_percentage > 70:
                    conclusion += "Recommendation: Excellent engagement level - maintain current approach."
                else:
                    conclusion += "Recommendation: Moderate engagement - consider adding interactive elements."
        
        return render_template('batch.html', results=results, stats=stats, conclusion=conclusion)
    
    return render_template('batch.html', results=results, stats=stats, conclusion=conclusion)

@app.route('/webcam')
def webcam():
    return render_template('webcam.html')

@app.route('/webcam_predict', methods=['POST'])
def webcam_predict():
    payload = request.get_json(force=True)
    image_data = payload.get('image')
    if not image_data:
        return jsonify({'error': 'Missing image data'}), 400

    try:
        header, encoded = image_data.split(',', 1)
        image_bytes = base64.b64decode(encoded)
    except Exception as e:
        return jsonify({'error': 'Invalid image data'}), 400

    prediction, confidence = predict_image_bytes(image_bytes)
    feedback, next_steps = generate_feedback(prediction)

    history = load_history()
    history.append({
        'timestamp': datetime.now().isoformat(),
        'prediction': prediction,
        'confidence': confidence,
        'feedback': feedback,
        'next_steps': next_steps,
        'image_path': ''
    })
    save_history(history)

    return jsonify({
        'prediction': prediction,
        'confidence': confidence,
        'feedback': feedback,
        'next_steps': next_steps
    })

@app.route('/visualization')
def visualization():
    history_data = load_history()
    category_colors = {
        'Looking Away': '#ff6b6b',
        'bored': '#f6c23e',
        'confused': '#4e73df',
        'drowsy': '#1cc88a',
        'frustrated': '#36b9cc'
    }
    stats = []
    timeline = []
    daily_counts = []

    if history_data:
        predictions = [h['prediction'] for h in history_data]
        for label in sorted(set(predictions), key=lambda x: predictions.count(x), reverse=True):
            stats.append({
                'label': label,
                'count': predictions.count(label),
                'color': category_colors.get(label, '#888888')
            })

        for item in history_data:
            timeline.append({
                'label': item['prediction'],
                'color': category_colors.get(item['prediction'], '#888888')
            })

        counts_by_date = {}
        for item in history_data:
            date_key = item['timestamp'][:10]
            if date_key not in counts_by_date:
                counts_by_date[date_key] = {label: 0 for label in category_colors.keys()}
            counts_by_date[date_key][item['prediction']] += 1

        for date_key in sorted(counts_by_date.keys()):
            row = {'date': date_key}
            row.update(counts_by_date[date_key])
            daily_counts.append(row)

    return render_template('visualization.html', stats=stats, timeline=timeline, daily_counts=daily_counts)

@app.route('/test')
def test():
    return 'Hello World! The app is running.'

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)