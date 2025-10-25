from flask import Flask, request, render_template 
import joblib 
from PIL import Image 
import numpy as np 
import io 

app = Flask(__name__) 

try:
    model=joblib.load('model.pkl')
    print("Model loaded successfully.") 
except FileNotFoundError:
    print("Model file not found. Please ensure 'model.pkl' is in the correct directory.") 

@app.route('/') 
def index():
    return render_template('index.html') 

@app.route('/predict', methods=['POST']) 
def predict():
    if model is None:
        return render_template('index.html',"Model not loaded") 
    
    if 'file' not in request.files:
        return render_template('index.html',prediction_text="file not uploaded") 
    
    file = request.files['file'] 

    if file:
        try:
            image_bytes= file.read()
            img=Image.open(io.BytesIO(image_bytes))

            img=img.convert('L') 

            img= img.resize((8,8), Image.Resampling.LANCZOS)

            img_array=np.array(img) 

            img_array=255- img_array 

            img_flattened= img_array.flatten()

            final_features =[img_flattened]

            prediction = model.predict(final_features) 

            return render_template('index.html', prediction_text=f'Predicted Digit: {prediction[0]}') 
        except Exception as e:
            return render_template('index.html', prediction_text=f"Error processing image: {str(e)}")