# 🏥 Health Insurance Cost Predictor

A regression neural network that predicts individual medical insurance costs based on personal health and demographic attributes, built with TensorFlow/Keras. Completed as part of the [freeCodeCamp Machine Learning with Python Certification](https://www.freecodecamp.org/learn/machine-learning-with-python/).

---

## Overview

This project trains a neural network to solve a **regression problem**: given a person's age, sex, BMI, number of children, smoking status, and region, predict their annual health insurance charges in USD. The model must achieve a **Mean Absolute Error (MAE) below $3,500** on the test set to pass.

---

## Dataset

The project uses the **Medical Cost Personal Dataset**, provided via the freeCodeCamp CDN as `insurance.csv`. It contains 1,338 records with the following features:

| Feature | Type | Description |
|---|---|---|
| `age` | int | Age of the primary beneficiary |
| `sex` | categorical | `male` / `female` |
| `bmi` | float | Body mass index |
| `children` | int | Number of dependants covered |
| `smoker` | categorical | `yes` / `no` |
| `region` | categorical | US region: `northeast`, `southeast`, `southwest`, `northwest` |
| `charges` | float | Annual insurance cost (target variable) |

---

## How It Works

1. **Data Loading** – Downloads `insurance.csv` from the freeCodeCamp CDN into a pandas DataFrame.
2. **Preprocessing** – Categorical columns (`sex`, `smoker`, `region`) are converted to numeric values. The dataset is split 80/20 into training and test sets. Features are normalized using `tf.keras.layers.Normalization`.
3. **Model Architecture** – A sequential Keras model:
   - `Normalization` layer (adapts to training data statistics)
   - `Dense` layer (64 units, ReLU activation)
   - `Dense` layer (64 units, ReLU activation)
   - `Dense` output layer (1 unit, linear activation)
4. **Training** – Compiled with `Adam` optimizer and `mean_absolute_error` loss, trained for ~100 epochs. Typically achieves an MAE well below the $3,500 threshold.
5. **Evaluation** – Final MAE and loss are reported on the held-out test set, along with a scatter plot comparing predicted vs. actual charges.

---

## Results

The model is evaluated against a hard requirement:

```
✅ You passed the challenge by keeping Mean Abs Error under $3500
```

A scatter plot of predicted vs. actual expenses is generated to visually assess model performance.

---

## Requirements

- Python 3.x
- TensorFlow 2.x
- pandas
- numpy
- matplotlib
- scikit-learn

Install dependencies:

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn
```

> The notebook is designed to run end-to-end in Google Colab.

---

## Project Structure

```
fcc_predict_health_costs_with_regression/
├── fcc_predict_health_costs_with_regression.ipynb   # Main notebook
└── LICENSE                                          # MIT License
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

- [freeCodeCamp](https://www.freecodecamp.org/) for the project challenge and starter code
- [Brett Lantz](https://www.packtpub.com/product/machine-learning-with-r/9781782162148) for the original Medical Cost Personal dataset
