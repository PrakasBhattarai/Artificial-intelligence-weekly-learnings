# Diabetes Prediction API

## Overview

This project implements a basic machine learning API using FastAPI.

The API uses a Random Forest Classifier trained on the Pima Indians Diabetes Dataset.

Users can submit patient feature values and receive a prediction and probability.

## Technologies

- Python
- FastAPI
- Uvicorn
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Jinja2
- SlowAPI

## Project Structure

diabetes-api/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── train_model.py
│   ├── diabetes.csv
│   ├── model.pkl
│   └── templates/
│       └── index.html
│
├── requirements.txt
└── README.md

## Running the Project

### Step 1

Install dependencies:

pip install -r requirements.txt

### Step 2

Move into the app directory:

cd app

### Step 3

Train the model:

python train_model.py

This creates model.pkl.

### Step 4

Start the FastAPI server:

uvicorn main:app --reload

### Step 5

Open the application:

http://127.0.0.1:8000

## API Documentation

FastAPI automatically provides Swagger documentation at:

http://127.0.0.1:8000/docs

## Error Handling

The API includes:

- Missing input validation
- Incorrect data type validation
- Negative-value validation
- Basic range validation
- Model loading error handling
- Prediction error handling
- Rate limiting

## Rate Limiting

The prediction endpoint allows:

10 requests per minute per client.
