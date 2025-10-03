# Student Score Prediction Regression Pipeline
This machine learning pipeline takes in a dataset of student final test scores and uses regression models to predict test scores.

## Prerequisites & Installation 
Paste the following command on your bash terminal to install dependencies 
```sh
pip install -r requirements.txt
```

## Executing Pipeline
Paste the following command on your bash terminal to run the pipeline
```sh
bash run.sh
```
or if you prefer to run the script directly (after making it executable):
```sh
chmod +x run.sh
./run.sh
```

### Parameters can be modified in the 'config.yaml' file
Parameters such as 'target variable', 'param_grid', 'cv', 'numerical_features', etc, can be modified in the 'config.yaml' file

## Data Dictionary
student_data.csv
Attribute Description
* `number_of_siblings` - Number of siblings.
* `direct_admission` - Mode of entering the school.
* `CCA` - Enrolled CCA.
* `learning_style` - Primary learning style.
* `student_id` - Unique ID for each student.
* `gender` - Gender type.
* `tuition` - Indication of whether the student has a tuition.
* `final_test` - Student's O-level mathematics examination score.
* `n_male` - Number of male classmates.
* `n_female` - Number of female classmates.
* `age` - Age of the student.
* `hours_per_week` - Number of hours student studies per week.
* `attendance_rate` - Attendance rate of the student (%).
* `sleep_time` - Daily sleeping time (hour:minutes).
* `wake_time` - Daily waking up time (hour:minutes).
* `mode_of_transport` - Mode of transport to school.
* `bag_color` - Colours of student's bag.

## Pipeline flow
1. EDA & Data Cleaning - inspecting the dataset for patterns, anomalies, and missing values.
2. Preprocessing - transform raw data into a machine learning model format through techniques like feature encoding, scaling, and engineering.
3. Model Development & Evaluation - build a baseline model(Linear, Ridge, Lasso, Random Forest, Gradient Boosting, Support Vector Regression), tuning algorithms, and assessing performance using metrics.
4. Hyperparameter Tuning - optimizing model performance by systematically searching for the best parameter combinations using techniques like GridSearchCV or RandomizedSearchCV.
5. Final Model Selection - choosing the model that best balances accuracy, generalization, and business relevance.

## Overview of Submitted folder
```text
.
├── eda.ipnyb
├── data
│   └── student_data.csv
├── requirements.txt
├── run.sh
├── main.py
├── eda.ipynb
└── src
    └── data_preparation.py
    └── model_training.py
    └── eda.py             #Class made to assist with EDA
    └── missingness.py     #Class made to identify missing mechanisms
    └── config.yaml
```

## EDA Findings
The model which performed the best in the EDA is between Random Forest and Gradient Boosting Regression models with the params - Random Forest: {'model__max_depth': 20, 'model__min_samples_leaf': 2, 'model__min_samples_split': 6, 'model__n_estimators': 260}
Gradient Boosting: {'model__learning_rate': np.float64(0.07340463611641415), 'model__max_depth': 7, 'model__min_samples_split': 3, 'model__n_estimators': 152}
## Feature Handling
Dropped duplicates, standardized category labels, filled CCA with KNNImputer, attendance_rate with linear regression based on its correlation with time_asleep, and final_test with median values. Created new features time_asleep, hours_squared, attendance_squared, attendance_x_hours, and attendance_x_hours_sleep to help improve accuracy of the models.

## Models Used
1. Linear Regression - the baseline model offering a straightforward way to understand the relationship between features and final_test. Its simplicity makes it ideal for initial benchmarking and interpretability.
2. Ridge Regression - applies L2 regularization to help mitigate multicollinearity and prevents overfitting by shrinking coefficients. Especially useful when features are correlated or dataset has high dimensionality.
3. Lasso Regression - applies L1 regularization to prevent overfitting and also perform feature selection by driving less important coefficients to zero. Especially useful for identifying most influential factors affecting resale prices and simplifying the model.
Random Forest Regression - an ensemble method that builds multiple decision trees and combines their predictions to improve accuracy and robustness. It handles non-linear relationships and interactions between features effectively, making it suitable for capturing complex patterns in student performance data, such as the impact of attendance and study hours.
Gradient Boosting Regression - an ensemble technique that builds trees sequentially, with each tree correcting the errors of the previous ones, leading to high predictive accuracy. It excels at modeling non-linear trends and is particularly effective for this project in optimizing predictions of final test scores based on diverse input features.
Support Vector Regression - a variant of Support Vector Machines that fits a hyperplane to the data with a margin of tolerance, balancing model complexity and prediction error. It’s well-suited for this project when dealing with potentially noisy data or when seeking a model that can generalize well across varying student profiles.

## Evaluation of Models
To evaluate model performance, the following metrics were used:
-Mean Absolute Error - Measuring the average of the absolute differences between the predicted values and the actual values to give a straightforward interpretation of how far the predicted values are from actual values.
-Mean Squared Error - Measuring the average of the squared differences between the predicted values and the actual values, penalizing larger errors more than smaller ones.
-Root Mean Squared Error - Root of MSE, which converts the error metric back to the same value as the target variable.
-R² Score - Measuring the proportion of the variance in the dependent variable (resale prices) that is predictable from the independent variables (features).

These metrics together give a well-rounded view of model performance from technical precision to business impact.

## Considerations for Deployment
- Reproducibility: The pipeline is modular and environment-agnostic, with dependencies clearly defined in requirements.txt.
- Configuration Flexibility: Parameters such as feature selection, cross-validation folds, and model hyperparameters are externalized in config.yaml, allowing easy tuning without modifying code.
- Scalability: While the current pipeline is designed for batch processing, it can be adapted for real-time predictions by wrapping the model in a REST API using frameworks like Flask or FastAPI.
- Integration: The pipeline outputs can be serialized using joblib or pickle, enabling integration with dashboards, web apps, or other analytics platforms.
- Monitoring & Retraining: For production use, it’s recommended to implement model monitoring (e.g., drift detection) and periodic retraining using updated resale transaction data.
