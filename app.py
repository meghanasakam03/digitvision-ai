
import streamlit as st
import joblib
from PIL import Image
from preprocessing import preprocess_image


# Page configuration
st.set_page_config(
    page_title="DigitVision AI",
    page_icon="🔢",
    layout="wide"
)


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("mnist_digit_classifier.pkl")


model = load_model()


# Sidebar
with st.sidebar:

    st.title("🔢 DigitVision AI")

    st.header("About the Project")

    st.write(
        "A machine learning application that recognizes "
        "handwritten digits from 0 to 9."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** SGD Classifier")
    st.write("**Dataset:** MNIST")
    st.write("**Input Size:** 28 × 28 pixels")
    st.write("**Classes:** 0 to 9")

    st.divider()

    st.subheader("How to Use")

    st.markdown("""
    1. Upload a handwritten digit.
    2. Select color inversion if needed.
    3. Check the processed image.
    4. Click Recognize Digit.
    """)


# Main heading
st.title("🔢 DigitVision AI")

st.caption("Intelligent Handwritten Digit Recognition")

st.divider()


# Model information cards
col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "SGD")
col2.metric("Image Size", "28 × 28")
col3.metric("Digit Classes", "10")

st.divider()


# Image uploader
st.subheader("Upload Your Handwritten Digit")

uploaded_file = st.file_uploader(
    "Choose an image containing a single digit",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    invert = st.checkbox(
        "Invert colors for white background",
        value=True
    )

    processed_image, features = preprocess_image(
        image, invert
    )

    # Display images side by side
    left, right = st.columns(2)

    with left:
        st.subheader("Original Image")
        st.image(image, width=250)

    with right:
        st.subheader("Preprocessed Image")
        st.image(processed_image, width=250)

    st.divider()

    # Prediction button
    if st.button(
        "Recognize Digit",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing your handwritten digit..."):

            prediction = model.predict(features)

        st.success("Prediction completed successfully!")

        st.metric("Recognized Digit", int(prediction[0]))

else:

    st.info("Please upload an image to begin recognition.")


# Footer
st.divider()

st.caption(
    "DigitVision AI | MNIST | Scikit-learn | Streamlit"
)
