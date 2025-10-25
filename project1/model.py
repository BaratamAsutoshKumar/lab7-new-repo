import joblib 
from sklearn.datasets import load_digits 
from sklearn .linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np 

#1. Load the digits dataset 
# The MNIST dataset is a colllection of 70,000 images of handwritten digits (0-9)
# scikit-learn provides a fucntion to load a smaller version (1797 images of 8x8 pixels)
digits = load_digits() 

#The data for each digit is an 8x8 iamge, flattened into a 64-element array.

X=digits.data 
y=digits.target 

print(f"Dataset loaded. Number of samples:{len(X)}" )
print(f"Shape of feature data (X){X.shape}")
print(f"Shape of target data (y): {y.shape}")

#2. Split the data into training and testing sets 
# This helps us evaluate the model's performance on unseen data
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)


#3. Train a Logistic Regression Model 
model = LogisticRegression(max_iter=5000)
print("Training the model...") 
model.fit(X_train, y_train) 
print("Model Training complete")


y_pred= model.predict(X_test) 
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy on Test set: {accuracy: .4f}")

#5. Save the trained model to a file
# We use joblib o serialize our model object into a file.
# This file can be loaded later in out Flask app to make predictions.

model_filename = 'model.pkl' 
joblib.dump(model, model_filename) 
print(f"Model saved to {model_filename}")
