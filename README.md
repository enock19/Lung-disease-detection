# Lung Disease Detection

A TensorFlow and Keras image-classification project for sorting chest X-ray images into:

- Lung opacity
- Normal
- Viral pneumonia

The implementation is contained in `Lung cancer detection.ipynb`. It builds a convolutional neural network (CNN), trains it on chest X-ray images, evaluates the model, plots training performance, and predicts the class of a single image.

## Project structure

The notebook expects the dataset to be organized as follows:

```text
Lung-disease-detection/
|-- Lung cancer detection.ipynb
`-- Lung X-Ray Image/
    `-- Lung X-Ray Image/
        |-- Lung_Opacity/
        |-- Normal/
        `-- Viral Pneumonia/
```

Folder names must match the class names used during training. The notebook also references a sample at:

```text
Lung X-Ray Image/Prediction/1.jpg
```

The dataset and prediction image are not included in this repository.

## Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- TensorFlow
- NumPy
- Matplotlib

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/enock19/Lung-disease-detection.git
   cd Lung-disease-detection
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, activate the environment with:

   ```bash
   .venv\Scripts\activate
   ```

3. Install the notebook dependencies:

   ```bash
   pip install tensorflow numpy matplotlib jupyter
   ```

4. Add the chest X-ray dataset to the directory shown in [Project structure](#project-structure).

## Usage

Start Jupyter:

```bash
jupyter notebook
```

Open `Lung cancer detection.ipynb`, update the dataset paths if needed, and run the cells in order.

The notebook:

1. Loads and resizes images to `64 x 64` pixels.
2. Normalizes pixel values from `[0, 255]` to `[0, 1]`.
3. Builds a CNN with convolution, pooling, dense, and dropout layers.
4. Trains the model for 10 epochs.
5. Evaluates the model on the validation/test data.
6. Plots training and validation accuracy and loss.
7. Predicts the class of an individual image.

## Notes

- The notebook uses the same directory as both training and validation data. For a reliable evaluation, separate the data into training and validation/test sets.
- The model configuration and a 10-epoch run are good starting points for experimentation, not an assurance of clinical accuracy.
- This project is for educational use and is not a medical diagnostic tool.
