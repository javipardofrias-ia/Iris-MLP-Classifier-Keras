
# Iris-MLP-Classifier-Keras — MLP for Iris Classification

## 📘 Description

This project implements a Multilayer Perceptron (MLP) using the `Keras` library (part of `TensorFlow`) to classify the well-known Iris dataset. The model is designed to distinguish between three species of iris flowers (`setosa`, `versicolor`, and `virginica`) based on four features: sepal length, sepal width, petal length, and petal width. The notebook serves as a practical example of building and training a neural network for a multi-class classification problem.

The project demonstrates key concepts such as data preprocessing, including data splitting and normalization, and defining a deep neural network architecture with multiple hidden layers and regularization to improve performance.

## 🛠️ Requirements

Ensure you have Python and the following libraries installed:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib
```

Libraries used:

  * `numpy` – For numerical operations.
  * `pandas` – For data manipulation.
  * `scikit-learn` – For dataset loading (`load_iris`), data splitting (`train_test_split`), and preprocessing (`OneHotEncoder`, `StandardScaler`).
  * `tensorflow` & `keras` – The primary libraries for building, compiling, and training the MLP model.
  * `matplotlib.pyplot` – For data visualization.

## 📊 Data Preprocessing

Preprocessing is a critical step to prepare the data for the MLP. This project follows these steps:

1.  **Dataset Loading**: The Iris dataset is loaded directly from `scikit-learn`.
2.  **Data Splitting**: The dataset is split into training, validation, and testing sets using `train_test_split`. A stratified split is performed to ensure the proportion of each class is maintained in all sets. The split ratio is 80% for a temporary set (which is then split again into 80% training and 20% validation) and 20% for the test set.
3.  **One-Hot Encoding**: The categorical labels (`setosa`, `versicolor`, `virginica`) are converted into a one-hot encoded format (`[1, 0, 0]`, `[0, 1, 0]`, etc.) using `OneHotEncoder`. This is necessary for the model to work correctly with the `categorical_crossentropy` loss function.
4.  **Standardization**: The numerical features are standardized using `StandardScaler`. This process scales the data to have a mean of 0 and a standard deviation of 1. This step is crucial because it ensures that all features contribute equally to the model's learning process, which helps the optimization algorithm converge faster and more efficiently. The scaler is only fitted on the training data to prevent data leakage.

## 🧠 AI Model Structure

The neural network is an MLP implemented as a `Sequential` model in Keras. Its architecture is as follows:

  * **Input Layer**: The input shape is defined by the four features of the Iris dataset.
  * **Hidden Layers**: The model consists of three dense hidden layers, each with 40 neurons and a `ReLU` activation function. `ReLU` is used to introduce non-linearity, allowing the model to learn complex patterns. Each hidden layer also uses `l1` regularization to prevent overfitting.
  * **Output Layer**: The final layer is a dense layer with 3 neurons, corresponding to the three flower species. It uses a `sigmoid` activation function.
  * **Compilation**: The model is compiled with the `SGD` optimizer, `categorical_crossentropy` as the loss function (suitable for multi-class classification), and `accuracy` as the metric to track performance during training. The optimizer is configured with a learning rate of `0.005` and a momentum of `0.42`.

## 🧬 Training and Results

The training process focuses on optimizing the model's weights to minimize the loss and maximize accuracy.

  * **Training Loop**: The model is trained for 300 epochs. The training history (loss and accuracy on both training and validation sets) is monitored at each epoch.
  * **Performance Metrics**: The loss and accuracy values are tracked for both the training and validation data, which helps to identify potential overfitting or underfitting.
  * **Evaluation**: After training, the model can be evaluated on the unseen test set to measure its generalization performance. The notebook demonstrates how to make predictions and calculate the final accuracy score.

## 🚀 How to Run

1.  Download or clone the repository.
2.  Open the notebook:
    ```bash
    jupyter notebook L2P2_MLP (4).ipynb
    ```
3.  Run the cells sequentially to:
      * Import the necessary libraries.
      * Load and preprocess the Iris dataset.
      * Define, compile, and train the MLP model.
      * Visualize the training history and evaluate the model's performance.
