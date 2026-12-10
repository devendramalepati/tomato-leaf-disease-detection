# Tomato Leaf Disease Detection

## About the Project

This is my Machine Learning project on tomato leaf disease detection.

I selected a tomato leaf dataset from Kaggle. It contains healthy and diseased tomato leaf images. My aim is to build a model that can identify the category of a tomato leaf image.

## Dataset

- Dataset: Tomato Leaf Disease Dataset
- Source: Kaggle
- Number of categories: 10
- Train images: 10,000
- Val images: 1,000
- Dataset folders: train and val

Categories:
1. Tomato___Bacterial_spot
2. Tomato___Early_blight
3. Tomato___Late_blight
4. Tomato___Leaf_Mold
5. Tomato___Septoria_leaf_spot
6. Tomato___Spider_mites Two-spotted_spider_mite
7. Tomato___Target_Spot
8. Tomato___Tomato_Yellow_Leaf_Curl_Virus
9. Tomato___Tomato_mosaic_virus
10. Tomato___healthy

## Project Structure

```
tomato-leaf-disease-detection/
  data/
    train/
    val/
  models/
    tomato_model.keras
  notebooks/
  reports/
  src/
    train.py
    predict.py
    evaluate.py
  app.py
  requirements.txt
  README.md
```

## Tools and Technologies

- Python
- TensorFlow / Keras
- Streamlit
- Kaggle
- Git and GitHub

## How to Run

Install the required packages:

```
pip install -r requirements.txt
```

Train the model:

```
python src/train.py
```

This trains a simple CNN for 10 epochs and saves the model to `models/tomato_model.keras`.

Predict one image:

```
python src/predict.py data/val/Tomato___healthy/image.jpg
```

Run the web app:

```
streamlit run app.py
```

Then upload a leaf photo in the browser and click Predict.

## Evaluate the Model

```
python src/evaluate.py
```

This prints validation accuracy, a classification report, and a confusion matrix.

## Results

- Validation accuracy: 0.829 (82.9%)
- Validation loss: 0.6003
- Trained for 10 epochs on 10,000 train images, tested on 1,000 val images.

## Project Status

Dataset selection and project planning are complete. Model training code, prediction code, evaluation code, and the web app are complete.
