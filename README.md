# Air Quality Prediction — Carbon Monoxide (CO)

## Project Overview

This project explores the use of machine learning to estimate **Carbon Monoxide (CO) concentration** using measurements from low-cost air quality sensors and meteorological variables.

The analysis uses the Air Quality dataset from the UCI Machine Learning Repository. It investigates the relationship between sensor responses, weather conditions, and the reference CO measurements, and develops regression models to predict CO concentration.

The project follows a time-aware machine learning workflow, with chronological data splitting and time-series cross-validation to better reflect how predictions would be made on future observations.

The final model is a tuned Random Forest regression pipeline. A Linear Regression model is also evaluated as a simpler, interpretable alternative.

## Project Objectives

- Explore and understand the relationship between sensor measurements and CO concentration.
- Prepare the dataset, handle missing values, and engineer time-based features.
- Establish baseline performance using simple regression benchmarks.
- Train and compare Linear Regression, Decision Tree, and Random Forest models.
- Evaluate models using chronological splitting and time-series cross-validation.
- Tune Random Forest hyperparameters and evaluate the final model.
- Save the trained model and provide a reusable prediction function.

## 2. Dataset and Features

### Dataset

The project uses the **UCI Air Quality dataset**, containing hourly measurements collected by an air quality monitoring station over approximately one year (March 2004 – April 2005).

The dataset includes:
- Reference analyser measurements for different pollutants.
- Responses from five metal oxide sensor channels.
- Meteorological measurements.
- Date and time information.

### Prediction Target

The target variable is:

| Variable | Description | Unit |
|---|---|---|
| `CO(GT)` | Reference Carbon Monoxide concentration | mg/m³ |

### Input Features

Eight features were selected as model inputs:

| Feature | Description |
|---|---|
| `PT08.S1(CO)` | Sensor response associated with CO |
| `PT08.S2(NMHC)` | Sensor response associated with non-methane hydrocarbons |
| `PT08.S3(NOx)` | Sensor response associated with nitrogen oxides |
| `PT08.S4(NO2)` | Sensor response associated with nitrogen dioxide |
| `PT08.S5(O3)` | Sensor response associated with ozone |
| `T` | Temperature |
| `RH` | Relative humidity |
| `AH` | Absolute humidity |

The other reference-analyser pollutant measurements were not used as predictors. This keeps the prediction task focused on estimating CO from the selected sensor and meteorological measurements.

### Data Preparation

The following preparation steps were applied:

1. **Loading:** The original semicolon-separated CSV file was loaded, interpreting commas as decimal separators.
2. **Missing-value conversion:** The dataset uses `-200` as a missing-measurement marker. These values were replaced with `NaN`.
3. **Target filtering:** Rows without a reference CO measurement were removed because they cannot be used for supervised training or evaluation.
4. **Timestamp preparation:** The `Date` and `Time` columns were combined into a timestamp index, and observations were sorted chronologically.
5. **Feature filtering:** Rows with missing values across all eight selected input features were removed.
6. **Feature imputation:** Remaining missing sensor measurements were handled using median imputation inside the model pipelines.

### Dataset Size After Preparation

| Stage | Number of rows |
|---|---:|
| Original dataset | 9,471 |
| After removing rows with missing CO target | 7,674 |
| After removing rows with all eight input features missing | 7,344 |

The resulting dataset was divided chronologically:

| Subset | Rows | Proportion |
|---|---:|---:|
| Training | 5,875 | 80% |
| Testing | 1,469 | 20% |

The test set therefore represents a later time period than the training set, rather than a randomly selected sample.

## 3. Methodology and Model Development

### 3.1 Baseline Models

Before training machine learning models, two baseline predictors were evaluated using `DummyRegressor`:

- **Mean baseline:** Predicts the mean CO concentration from the training data for every observation.
- **Median baseline:** Predicts the median CO concentration from the training data for every observation.

These baselines establish a reference point for determining whether the trained models provide meaningful predictive value.

### 3.2 Regression Models

Three regression algorithms were initially trained and compared:

| Model | Configuration |
|---|---|
| Linear Regression | Standard linear regression |
| Decision Tree Regressor | Maximum depth = 6 |
| Random Forest Regressor | 200 trees |

The models were implemented using Scikit-learn pipelines.

Median imputation was included inside each pipeline using `SimpleImputer(strategy="median")`. This ensures that missing feature values are handled during model training and prediction without calculating imputation values from the test data.

### 3.3 Evaluation Metrics

Model performance was measured using three regression metrics:

- **Mean Absolute Error (MAE):** Average absolute difference between actual and predicted CO concentrations.
- **Root Mean Squared Error (RMSE):** Square root of the average squared prediction error, giving greater weight to larger errors.
- **R² Score:** Measures how much of the variation in the target variable is explained by the model.

Lower MAE and RMSE indicate better predictions, while a higher R² indicates better explanatory performance.

### 3.4 Time-Series Cross-Validation

A five-fold `TimeSeriesSplit` strategy was used to evaluate model performance on the training data.

Unlike random cross-validation, this approach preserves chronological order:
- Each validation fold occurs after its corresponding training observations.
- The training window expands across successive folds.
- Future observations are not used to predict earlier observations.

Linear Regression and Random Forest were compared using the R² score across all five folds.

### 3.5 Calendar Feature Engineering

The hourly data showed recurring daily patterns, including rush-hour peaks. Weekend traffic patterns may also differ from weekdays.

Three calendar features were therefore introduced:

| Feature | Description |
|---|---|
| `hour_sin` | Sine encoding of the hour of the day |
| `hour_cos` | Cosine encoding of the hour of the day |
| `is_weekend` | Binary indicator: 1 for Saturday/Sunday, 0 otherwise |

Sine and cosine encoding represents the hour cyclically, keeping adjacent hours such as 23:00 and 00:00 close in the feature space.

The original eight sensor and weather features were retained separately from the eleven-feature dataset to allow a direct comparison.

### 3.6 Hyperparameter Tuning

Random Forest was tuned using `GridSearchCV` with the same five-fold time-series cross-validation strategy.

The following parameter combinations were evaluated:

| Parameter | Values |
|---|---|
| `min_samples_leaf` | 1, 3, 10 |
| `max_features` | 0.33, 0.66, 1.0 |
| `n_estimators` | Fixed at 200 |

The search used R² as its scoring metric.

The best configuration was:

- `min_samples_leaf = 3`
- `max_features = 0.66`
- Mean cross-validation R² = **0.886**

The best estimator was then refitted on the complete training dataset before final evaluation on the chronological test set.

## 4. Results and Model Comparison

### 4.1 Test Set Performance

All models were evaluated on the same chronological test set of 1,469 observations.

| Model | MAE (mg/m³) | RMSE (mg/m³) | R² |
|---|---:|---:|---:|
| Dummy (Median) | 1.000 | 1.301 | -0.001 |
| Dummy (Mean) | 1.068 | 1.320 | -0.030 |
| Linear Regression | 0.344 | 0.484 | 0.862 |
| Random Forest (200 trees) | 0.368 | 0.538 | 0.829 |
| Decision Tree (depth 6) | 0.411 | 0.642 | 0.756 |
| **Tuned Random Forest** | **0.322** | **0.476** | **0.866** |

The tuned Random Forest achieved the best test-set performance across all three metrics.

Its MAE of 0.322 mg/m³ represents a substantial improvement over the median baseline MAE of 1.000 mg/m³.

However, Linear Regression performed very closely, with an R² of 0.862 compared with 0.866 for the tuned Random Forest.

### 4.2 Cross-Validation Results

Five-fold time-series cross-validation was used to compare Linear Regression and Random Forest.

| Fold | Linear Regression R² | Random Forest R² |
|---|---:|---:|
| Fold 1 | 0.902 | 0.888 |
| Fold 2 | 0.829 | 0.922 |
| Fold 3 | 0.900 | 0.939 |
| Fold 4 | 0.842 | 0.884 |
| Fold 5 | 0.786 | 0.749 |
| **Mean** | **0.852** | **0.876** |

Random Forest performed better in three of the five folds, while Linear Regression performed better in the remaining two.

The fold-to-fold variation was approximately 0.06, indicating that the small test-set performance difference between the final Random Forest and Linear Regression should not be treated as decisive.

### 4.3 Key Findings

1. **The tuned Random Forest achieved the highest test-set score.** Its R² was 0.866, compared with 0.862 for Linear Regression. The difference is small, and both models should be considered comparable.

2. **Linear Regression remains a strong alternative.** It offers a simpler and more interpretable model while delivering nearly the same predictive performance.

3. **The trained models substantially outperformed the dummy baselines.** The final model reduced MAE from 1.000 to 0.322 mg/m³ compared with the median baseline.

4. **Data preparation had a significant impact.** Removing rows with all eight predictor features missing improved Linear Regression's R² from approximately 0.77 to 0.86. This comparison involved a slightly different test period because rows were removed.

5. **Calendar features helped Random Forest slightly, but not Linear Regression.** Mean cross-validation R² increased from 0.876 to 0.884 for Random Forest, while Linear Regression decreased from 0.852 to 0.844.

6. **Hyperparameter tuning provided only a marginal improvement.** The best configuration achieved a mean cross-validation R² of 0.886, compared with 0.884 for the default configuration.

### 4.4 Feature Analysis

Feature ablation using Linear Regression showed that:

- `PT08.S2(NMHC)` alone achieved an R² of 0.774.
- `PT08.S1(CO)` alone achieved an R² of 0.693.
- All eight features together achieved an R² of 0.862.
- All five sensor features without weather variables achieved an R² of 0.852.
- Weather variables alone achieved an R² of -0.026.

These results indicate that the sensor measurements contain most of the predictive information. Temperature and humidity provide a smaller additional contribution.

The sensor features are also correlated, meaning their individual ablation scores and feature importance values can reflect overlapping information rather than independent effects.

### 4.5 Error Analysis

The error analysis of Linear Regression showed a tendency to:

- Over-predict at low CO concentrations.
- Under-predict at high CO concentrations.
- Produce slightly negative predictions in some cases.

Daily mean residuals remained slightly above zero, with no clear drift from February to April. Two unexplained residual episodes were observed around 26 February and 11–13 March.

This error analysis was performed on Linear Regression and the untuned Random Forest before selecting the final tuned model.

## 5. Limitations and Future Work

### 5.1 Limitations

Despite achieving good predictive performance, this experiment has several limitations.

**1. Limited temporal coverage**

The dataset covers approximately 13 months from a single monitoring location. The test period covers roughly 2.5 months, from winter into spring. Neither model has been evaluated across a complete unseen year, so seasonal generalisation remains untested.

**2. Test-set reuse**

The test set was used for model comparison, error analysis, and feature ablation. Consequently, the final test score should not be considered a completely unbiased estimate from an untouched holdout dataset.

**3. Small performance difference between models**

The tuned Random Forest only marginally outperformed Linear Regression. The cross-validation folds also showed considerable variation, and neighbouring hourly observations are not independent.

**4. Correlated sensor features**

Some sensor features, particularly S1, S2, and S5, are strongly correlated. Their feature importance and ablation results therefore represent overlapping predictive information rather than independent contributions.

**5. Limited weather-feature analysis**

Temperature and humidity were evaluated as additive features. Interactions between sensor responses and weather variables were not investigated.

**6. Residual behaviour and possible sensor drift**

The residual-over-time analysis covered a limited period. The two unusual residual episodes around 26 February and 11–13 March were not investigated, and sensor drift cannot be ruled out.

**7. No external validation**

The model has not been tested using data from an independent monitoring location or a different year.

**8. No production infrastructure**

The current project does not include automated retraining, model serving, or production monitoring.

### 5.2 Future Work

The following experiments and improvements are planned:

1. **Target transformation:** Experiment with a log-transformed target or another approach to avoid negative predictions, particularly because prediction errors increase at higher CO concentrations.

2. **Residual investigation:** Examine the unusual residual episodes around 26 February and 11–13 March to identify possible patterns or data-quality issues.

3. **Automated testing:** Add tests for input schema, missingness, chronological ordering, and prediction output.

4. **Reproducible training pipeline:** Consolidate the reusable modules into a reproducible training entry point.

5. **External validation:** Evaluate the model on data from another monitoring location or year when suitable data becomes available.

6. **Model deployment and monitoring:** Explore model serving, prediction logging, performance monitoring, and retraining workflows.

## 6. Project Structure and Usage

### Project Structure

The project is organized into separate directories for data, notebooks, reusable Python modules, and trained models.

```text
air-quality-project/
│
├── data/
│   └── air_quality/
│       └── raw/
│           └── AirQualityUCI.csv
│
├── notebooks/
│   └── 02_CarbonMonoxide_analysis.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── split_data.py
│   ├── baseline.py
│   ├── model_training.py
│   ├── model_tuning.py
│   ├── model_evaluation.py
│   ├── model_saving.py
│   └── prediction.py
│
└── models/
    └── co_random_forest.joblib
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `data_loader.py` | Loads the raw air quality dataset. |
| `preprocessing.py` | Handles missing values and removes rows without a target value. |
| `features.py` | Creates the timestamp index and calendar-based features. |
| `split_data.py` | Separates input features and target, then performs a chronological train-test split. |
| `baseline.py` | Establishes baseline performance using mean and median predictions. |
| `model_training.py` | Trains and compares the initial regression models. |
| `model_tuning.py` | Tunes Random Forest hyperparameters using time-series cross-validation. |
| `model_evaluation.py` | Evaluates the final model and prepares prediction results. |
| `model_saving.py` | Saves and reloads the trained model using Joblib. |
| `prediction.py` | Provides a reusable prediction function with input validation. |

### Model Artifact

The selected tuned Random Forest model is saved as:

`models/co_random_forest.joblib`

The saved model can be loaded independently of the training notebook and used through the reusable prediction function.

### Implementation Approach

The original notebook was used to develop and validate the modelling workflow. The reusable Python modules separate the main stages of that workflow into smaller components, making the project easier to maintain, test, and extend.

## 7. Reproducibility and Technical Details

### Technologies and Libraries

The project uses Python and the following libraries:

| Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading, manipulation, and analysis |
| NumPy | Numerical operations and calendar feature calculations |
| Scikit-learn | Data imputation, regression models, cross-validation, hyperparameter tuning, and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Joblib | Saving and loading the trained model |
| Jupyter Notebook | Interactive analysis and experimentation |

### Environment Setup

Create and activate a Python virtual environment from the project root:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

### Reproducing the Analysis

1. Place the original `AirQualityUCI.csv` dataset in `data/air_quality/raw/`.
2. Open the analysis notebook in the `notebooks/` directory.
3. Execute the notebook cells in their original sequence.
4. The notebook performs data cleaning, feature preparation, model training, cross-validation, hyperparameter tuning, and final evaluation.
5. The selected model can be saved and loaded using the reusable functions in `src/model_saving.py`.

### Reproducibility Considerations

- The train-test split preserves chronological order rather than randomly shuffling observations.
- `TimeSeriesSplit` is used for time-series cross-validation.
- Random Forest and Decision Tree models use a fixed random state of 42.
- Median imputation is performed within model pipelines.
- The tuned Random Forest uses the selected hyperparameters identified through GridSearchCV.

**Note:** The project currently documents the libraries required by the implemented code. Exact package versions and a pinned `requirements.txt` file have not yet been established.

## 8. Conclusion and Project Takeaways

### Conclusion

This project developed a machine learning workflow to estimate carbon monoxide (CO) concentrations using sensor measurements and meteorological variables from the UCI Air Quality dataset.

Three regression approaches—Linear Regression, Decision Tree, and Random Forest—were evaluated against simple mean and median baselines. The experiments showed that sensor measurements provide substantial predictive information about CO concentration.

The tuned Random Forest achieved the best test-set performance, with an R² score of 0.866, MAE of 0.322, and RMSE of 0.476. However, Linear Regression achieved a comparable R² score of 0.862 with a simpler model structure.

The results suggest that model complexity does not automatically translate into a substantial performance improvement. Model selection should consider predictive performance, interpretability, and practical requirements.

### Key Project Takeaways

Through this project, the following concepts and practices were explored:

- Cleaning real-world sensor data, including handling missing values and invalid measurements.
- Working with timestamp-based datasets and preserving chronological order.
- Building regression pipelines with median imputation.
- Establishing baseline performance before evaluating more complex models.
- Comparing linear and tree-based regression algorithms.
- Using time-series cross-validation instead of random cross-validation.
- Investigating feature contributions through feature ablation and model feature importance.
- Performing error analysis to understand model behaviour beyond aggregate metrics.
- Engineering calendar-based features and evaluating their impact.
- Tuning model hyperparameters using GridSearchCV.
- Saving trained models and implementing a reusable prediction function.
- Organizing notebook experimentation into reusable Python modules.

### Future Direction

The project provides a foundation for further work in machine learning engineering. Potential next steps include:

- Investigating prediction errors at higher CO concentrations.
- Testing target transformations and additional feature interactions.
- Adding automated tests for input validation and prediction behaviour.
- Creating a reproducible training entry point.
- Evaluating the model on independent datasets or monitoring locations.
- Exploring model deployment, prediction monitoring, and retraining workflows.

### Final Note

This project is an experimental machine learning implementation using historical air quality data. Its results demonstrate performance on the available dataset and should not be interpreted as evidence of generalization to other locations, monitoring systems, or time periods without further validation.