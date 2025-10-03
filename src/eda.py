import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import randint, uniform
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso, Ridge, ElasticNet
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVR

#from src.eda import eda as e
 
class eda:
    def __init__(self, name):
        self.name = name
    @staticmethod
    def bar(df=None, feature=None, hue=None, figsize=(12, 6)):  
        plt.figure(figsize=figsize)
        ax = sns.countplot(data=df, x=feature, hue=hue)  # Use ax for easier manipulation
        # Rotate x-axis labels for readability
        ax.tick_params(axis='x', rotation=45)
        # Annotate the bars with counts (your original logic)
        for p in ax.patches:
            ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=10)
        plt.title(f'Count of {feature}')
        plt.tight_layout()  # Adjust layout to prevent cutoff after rotation
        plt.show()
    @staticmethod
    def bar_asc(df=None, feature=None, hue=None, figsize=(12, 6)):  
        plt.figure(figsize=figsize)
        ax = sns.countplot(data=df, x=feature, hue=hue, order=df[feature].value_counts().index)  
        # Rotate x-axis labels for readability
        ax.tick_params(axis='x', rotation=45)
        # Annotate the bars with counts (your original logic)
        for p in ax.patches:
            ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=10)
        plt.title(f'Count of {feature}')
        plt.tight_layout()  # Adjust layout to prevent cutoff after rotation
        plt.show()
    @staticmethod
    def box(df=None, x=None, y=None, figsize=(12, 6), palette='Set2'):
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=df, x=x, y=y, palette=palette)
        plt.title(f'{y} by {x}')
        plt.xticks(rotation=45)  # Rotate x-axis labels
    @staticmethod
    def scatter(df=None, x=None, y=None, figsize=(12, 6)):
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df, x=x, y=y)
        plt.title(f'{y} by {x}')   
    @staticmethod
    def spearman(df: pd.DataFrame, numerical_features: list, figsize=(12, 8), cmap='coolwarm'):
        """
        Plots a Spearman correlation heatmap for selected numerical features.

        Parameters:
        - df: pandas DataFrame containing the dataset
        - numerical_features: list of column names to include in the correlation
        - figsize: tuple for figure size
        - cmap: colormap for heatmap
        """
        spearman_vars = df[numerical_features].dropna()
        corr = spearman_vars.corr(method='spearman')

        plt.figure(figsize=figsize)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap)
        plt.title('Spearman Correlation Matrix')
        plt.tight_layout()
        plt.show()
    @staticmethod
    def pearson(df: pd.DataFrame, numerical_features: list, figsize=(12, 8), cmap='coolwarm'):
        """
        Plots a Spearman correlation heatmap for selected numerical features.

        Parameters:
        - df: pandas DataFrame containing the dataset
        - numerical_features: list of column names to include in the correlation
        - figsize: tuple for figure size
        - cmap: colormap for heatmap
        """
        pearson_vars = df[numerical_features].dropna()
        corr = pearson_vars.corr(method='pearson')

        plt.figure(figsize=figsize)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap)
        plt.title('Pearsons Correlation Matrix')
        plt.tight_layout()
        plt.show()
    @staticmethod
    def split_data(df, target):
        # Separate data into features and target variable
        X = df.drop(columns=[target])
        y = df[target]
        return X, y
    @staticmethod
    def split_train(X, y):
        # Split the data into training, validation, and test sets
        from sklearn.model_selection import train_test_split
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
        return X_train, X_val, X_test, y_train, y_val, y_test
    @staticmethod
    def scale_data(features, X_train):
        # Create a numerical transformer pipeline
        numerical_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())])    
        preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, features)
        ])
        X_processed = preprocessor.fit_transform(X_train)
        return X_processed
    @staticmethod
    def train_baseline(models, preprocessor, X_train, X_val, y_train, y_val):
        results = []
        for name, model in models.items():
        # Create pipeline with preprocessor and model
            pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
            
            # Fit model on training data
            pipeline.fit(X_train, y_train)
            
            # Predict on validation data
            y_val_pred = pipeline.predict(X_val)
            
            # Calculate metrics on validation set
            mse = mean_squared_error(y_val, y_val_pred)
            mae = mean_absolute_error(y_val, y_val_pred)
            rmse = root_mean_squared_error(y_val, y_val_pred)
            r2 = r2_score(y_val, y_val_pred)
            
            # Residuals for RSE
            residuals = y_val - y_val_pred
            rse = np.std(residuals)  # Approximate RSE as standard deviation of residuals
            
            # R² SD via cross-validation on training data
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='r2')
            r2_sd = cv_scores.std() if len(cv_scores) > 1 else 0.0
            
            # Store results
            results.append((name, mse, rmse, mae, rse, r2, r2_sd))
            
            # Print results
            print(f"{name} → MSE: {mse:.2f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}, RSE: {rse:.2f}, R²: {r2:.2f}, R² SD: {r2_sd:.4f}")
    @staticmethod
    def tune_models_random(models_params, X_train, y_train, X_val, y_val, preprocessor, n_iter=20): # Function to perform random search and evaluate
        results = {}
        
        for name, mp in models_params.items():
            # Create pipeline
            pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', mp['model'])])
            
            # Randomized search with cross-validation
            random_search = RandomizedSearchCV(
                pipeline,
                mp['params'],
                n_iter=n_iter,  # Number of random combinations to try
                cv=5,
                scoring='r2',
                n_jobs=-1,  # Use all available cores
                random_state=42,  # For reproducibility
                verbose=1
            )
            
            # Fit random search
            random_search.fit(X_train, y_train)
            
            # Best model and parameters
            best_model = random_search.best_estimator_
            best_params = random_search.best_params_
            best_score = random_search.best_score_
            
            # Predict on validation set with best model
            y_val_pred = best_model.predict(X_val)
            
            # Calculate additional metrics on validation set
            mse = mean_squared_error(y_val, y_val_pred)
            mae = mean_absolute_error(y_val, y_val_pred)
            rmse = np.sqrt(mse)
            residuals = y_val - y_val_pred
            rse = np.std(residuals)
            r2 = r2_score(y_val, y_val_pred)
            
            # Store results
            results[name] = {
                'best_params': best_params,
                'best_cv_score': best_score,
                'val_mse': mse,
                'val_mae': mae,
                'val_rmse': rmse,
                'val_rse': rse,
                'val_r2': r2
            }
            
            # Print results
            print(f"\n{name} Tuning Results:")
            print(f"Best Parameters: {best_params}")
            print(f"Best CV R²: {best_score:.4f}")
            print(f"Validation MSE: {mse:.2f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}, RSE: {rse:.2f}, R²: {r2:.2f}")        
        return results
    @staticmethod
    def evaluate_best_models(results, X_train, y_train, X_test, y_test, preprocessor):
        model_configs = {}
        
        # Extract and configure models from results
        for name, res in results.items():
            params = res['best_params']
            if name == 'RandomForest':
                model_configs[name] = {
                    'model': RandomForestRegressor(
                        max_depth=params.get('model__max_depth'),
                        min_samples_leaf=params.get('model__min_samples_leaf'),
                        min_samples_split=params.get('model__min_samples_split'),
                        n_estimators=params.get('model__n_estimators'),
                        random_state=42
                    ),
                    'name': name
                }
            elif name == 'GradientBoosting':
                model_configs[name] = {
                    'model': GradientBoostingRegressor(
                        learning_rate=params.get('model__learning_rate'),
                        max_depth=params.get('model__max_depth'),
                        min_samples_split=params.get('model__min_samples_split'),
                        n_estimators=params.get('model__n_estimators'),
                        random_state=42
                    ),
                    'name': name
                }
            elif name == 'SVR':
                model_configs[name] = {
                    'model': SVR(
                        kernel=params.get('model__kernel', 'rbf'),
                        C=params.get('model__C', 1.0),
                        epsilon=params.get('model__epsilon', 0.1),
                        gamma=params.get('model__gamma', 'scale')
                    ),
                    'name': name
                }

        results_test = {}
        
        for model_info in model_configs.values():
            name = model_info['name']
            model = model_info['model']
            
            # Create pipeline
            pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
            
            # Fit on training data
            pipeline.fit(X_train, y_train)
            
            # Predict on test data
            y_test_pred = pipeline.predict(X_test)
            
            # Calculate metrics on test set
            mse = mean_squared_error(y_test, y_test_pred)
            mae = mean_absolute_error(y_test, y_test_pred)
            rmse = np.sqrt(mse)
            residuals = y_test - y_test_pred
            rse = np.std(residuals)
            r2 = r2_score(y_test, y_test_pred)
            
            # Store results
            results_test[name] = {
                'test_mse': mse,
                'test_mae': mae,
                'test_rmse': rmse,
                'test_rse': rse,
                'test_r2': r2
            }
            
            # Print results
            print(f"\n{name} Test Results:")
            print(f"Test MSE: {mse:.2f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}, RSE: {rse:.2f}, R²: {r2:.2f}")       
        return results_test