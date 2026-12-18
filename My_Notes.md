# Machine Learning Notes

> A concise, structured summary of core Machine Learning concepts, evaluation metrics, and essential Python libraries.
> *(خلاصه‌ای منظم و کاربردی از مفاهیم پایه یادگیری ماشین، معیارهای ارزیابی و کتابخانه‌های اصلی پایتون)*

---

## 1. Machine Learning Workflow
In Machine Learning, we usually work with large volumes of data to make predictions across different domains. The standard workflow follows these four steps:

1. **Clean the data** *(پاک‌سازی داده‌ها)*
2. **Select the proper algorithm** *(انتخاب الگوریتم مناسب)*
3. **Train the model** *(آموزش مدل)*
4. **Predict new cases** *(پیش‌بینی موارد جدید)*

---

## 2. Supervised vs. Unsupervised Learning

- **Supervised Learning:** We teach the model using labeled data for future predictions.
- **Unsupervised Learning:** The model works on its own to discover patterns and information from unlabeled data.

| Feature | Supervised Learning | Unsupervised Learning |
| :--- | :--- | :--- |
| **Core Tasks** | • **Classification:** Classifies labeled data<br>• **Regression:** Predicts trends using previous labeled data | • **Clustering:** Finds patterns and groupings from unlabeled data |
| **Evaluation** | Has more evaluation methods than unsupervised learning | Has fewer evaluation methods than supervised learning |
| **Environment** | Controlled environment | Less controlled environment |

---

## 3. Regression
Regression is the process of predicting a **continuous value**. *(یکی از روش‌های بسیار مرسوم برای داده‌های پیوسته)*

- **Independent variable ($x$):** Input/feature variable (description, etc.)
- **Dependent variable ($y$):** Target/goal variable (the continuous value we want to predict)

**Types of Regression:**
1. Simple Linear Regression
2. Multiple Linear Regression
3. Non-Linear Regression

### A. Simple Linear Regression
Assumes a straight-line relationship between one independent variable ($x_1$) and the target ($y$):

$$\hat{y} = \theta_0 + \theta_1 x_1$$

- $\hat{y}$ (*y hat*): The predicted value of the dependent variable.
- $x_1$: The independent variable.
- $\theta_0$ (*Intercept*): The point where the line crosses the y-axis.
- $\theta_1$ (*Slope / Gradient*): The slope of the fitting line.
- $\theta_0$ and $\theta_1$ are also called the **coefficients** (parameters) of the linear equation.

> **نکته:** بهترین خط، خطی است که کمترین مقدار خطا (MSE) را داشته باشد. رگرسیون خطی یکی از ساده‌ترین روش‌هاست.

### B. Multiple Linear Regression (Key Notes)
- **Theoretical Defense:** Have a logical/theoretical reason when choosing independent variables ($X$). Using too many $X$s may cause **overfitting**.
- **Non-continuous Variables:** $X$s do not need to be continuous. For categorical data, assign numeric values (e.g., `1` and `2`).
- **Linear Relationship:** Test your variables using scatter plots or logic first. If the relationship is not linear, use **Non-Linear Regression**. *(اول خودمان باید رابطه را ببینیم تا بعد کامپیوتر بتواند آن را حساب کند.)*

### C. Normalization
To normalize data quickly, we can divide all values by the maximum value in the dataset:

$$x_{\text{normalized}} = \frac{x}{x_{\max}}$$

---

## 4. Model Evaluation (Error Metrics)

| Metric | Formula | Description |
| :--- | :--- | :--- |
| **MAE** *(Mean Absolute Error)* | $$\frac{1}{n}\sum_{j=1}^{n} \Vert{}y_j - \hat{y}_j\Vert{}$$ | Average of absolute differences between actual and predicted values. |
| **MSE** *(Mean Squared Error)* | $$\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$ | Average of squared residual errors. Can be minimized via **Math** or **Optimization**. |
| **RMSE** *(Root Mean Squared Error)* | $$\sqrt{\frac{1}{n}\sum_{j=1}^{n} (y_j - \hat{y}_j)^2}$$ | Interpretable in the same units as the target variable ($y$). |
| **RAE** *(Relative Absolute Error)* | $$\frac{\sum_{j=1}^{n} \Vert{}y_j - \hat{y}_j\Vert{}}{\sum_{j=1}^{n} \Vert{}y_j - \bar{y}\Vert{}}$$ | Ratio of total absolute error to the error of a simple mean model. |
| **RSE** *(Relative Squared Error)* | $$\frac{\sum_{j=1}^{n} (y_j - \hat{y}_j)^2}{\sum_{j=1}^{n} (y_j - \bar{y})^2}$$ | Ratio of total squared error to the variance of the target. |
| **$R^2$ Score** | $$1 - \text{RSE}$$ | Popular accuracy metric showing how close data values are to the fitted line. **Higher is better.** |

> **چرا در MSE و RMSE توان ۲ می‌گیریم؟** هم برای اینکه مقادیر منفی و مثبت همدیگر را خنثی نکنند و هم برای اینکه خطاهای بزرگتر برجسته‌تر شوند (مقیاس بهتر).

---

## 5. Essential Python Libraries
We mostly work in **Jupyter Notebook** using **CSV** (*Comma-Separated Values*) files, which are the standard format among data scientists.

> **جمع‌بندی سریع:** `NumPy` برای کار با اعداد و ماتریس‌ها، `Pandas` برای مدیریت داده‌ها و تیترگذاری، و `Matplotlib` برای رسم نمودار و نمایش زیبای داده‌ها.

### NumPy (Numerical Python)
Works efficiently with arrays and matrices. Note: `np.nan` represents a missing/unknown value.

```python
import numpy as np

# Creating arrays
a = np.array(5)              # Scalar array
a = np.arange(15)            # Array from 0 to 14
a_matrix = a.reshape(3, 5)   # Reshape into 3x5 matrix

# Inspection & Zeros
print(a.shape)               # (15,)
print(a.ndim)                # 1
print(a.size)                # 15
print(a.dtype)               # int64
np.zeros((3, 4))             # 3x4 matrix of zeros

# Basic Operations
a = np.array([20, 30, 40, 50])
b = np.arange(4)             # [0, 1, 2, 3]
print(a - b)                 # [20, 29, 38, 47]
print(a + b)                 # [20, 31, 42, 53]