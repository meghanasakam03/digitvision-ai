
# 🔢 DigitVision AI


## 🌐 Live Application

[![Streamlit App](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-digitvision.streamlit.app/)

Try the application online without installing any software.


### Intelligent Handwritten Digit Recognition

DigitVision AI is an end-to-end machine learning project
that recognizes handwritten digits from 0 to 9 using
the MNIST dataset and an interactive Streamlit application.

## 🎯 Project Objective

To develop a machine learning model that accurately
classifies handwritten digits and provides a user-friendly
interface for real-time predictions.

## ✨ Features

- Handwritten digit recognition from 0 to 9
- Interactive Streamlit interface
- PNG, JPG and JPEG image support
- Image preprocessing and normalization
- White and black background support
- Side-by-side image visualization
- Real-time digit prediction
- Cached machine learning model



## 📸 Application Screenshots

### 1. Application Interface

The interactive Streamlit dashboard provides a simple
and user-friendly interface for handwritten digit recognition.

![Application Interface](Screenshots/app_interface.png)

### 2. Handwritten Digit Prediction

The application displays the original image, preprocessed
image and predicted digit using the trained SGD Classifier.

![Prediction Result](Screenshots/prediction_result.png)



## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Joblib
- Streamlit
- Google Colab
- Visual Studio Code

## 📊 Dataset

The project uses the MNIST handwritten digit dataset.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Image type: Grayscale
- Number of classes: 10

## 🧠 Machine Learning Model

The application uses an SGD Classifier trained on
normalized MNIST image data.

The model is saved using Joblib and loaded into
the Streamlit application for predictions.

## ⚙️ Image Preprocessing

1. Convert the uploaded image to grayscale.
2. Invert colors when required.
3. Enhance image contrast.
4. Remove low-intensity background pixels.
5. Crop unnecessary background space.
6. Resize while maintaining aspect ratio.
7. Center the digit on a 28 × 28 canvas.
8. Normalize pixel values between 0 and 1.
9. Flatten the image into 784 input features.

## 🔄 Project Workflow

Image Upload → Image Preprocessing → Feature Extraction
→ Trained SGD Classifier → Digit Prediction

## 📁 Project Structure

    MNIST_Project/
    ├── app.py
    ├── preprocessing.py
    ├── mnist_digit_classifier.pkl
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## 🚀 Run Locally

Install the required dependencies:

    pip install -r requirements.txt

Start the Streamlit application:

    python -m streamlit run app.py

## 📌 Future Improvements

- Automatic background detection
- Prediction confidence scores
- Class probability visualization
- Interactive drawing canvas
- Improved classification accuracy

## 📝 Conclusion

This project demonstrates the complete machine learning
workflow, including data exploration, preprocessing,
model training, evaluation, model serialization and
application development.

It also highlights the importance of consistent image
preprocessing when applying a trained machine learning
model to real-world handwritten images.
