# Standard library imports
import logging
from typing import Any, Dict, Tuple
import re

# Related third-party imports
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from scipy.stats import randint, uniform

class ModelTraining:
    """
    A class to train and evaluate ML models on student score dataset.

    Attributes:
    ------------
    config: (Dict[str, Any])
        Configuration dictionary containing parameters for model training & evaluation.
    preprocessor: sklearn.compose.ColumnTransformer
        A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
    """

    def __init__(self, config: Dict[str, Any], preprocessor: ColumnTransformer):
        """
        Initialize ModelTraining class with config & preprocessor.

        Args:
        ------
            config (Dict[str, Any]): Configuration dictionary containing parameters for model training & evaluation.
            preprocessor (sklearn.compose.ColumnTransformer): A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
        """
        self.config = config
        self.logger = logging.getLogger('student_project')  # Use global logger
        self.preprocessor = preprocessor
        self.tuned_models = self._load_tuned_models()
        self.logger.info("ModelTraining initialized with tuned models: %s", list(self.tuned_models.keys()))

    def _load_tuned_models(self) -> Dict[str, Dict[str, Any]]:
        """
        Load and instantiate tuned models from config.

        Returns:
        --------
        dict: Dictionary of tuned model configurations with instantiated models and parameter distributions.
        """
        tuned_models = {}
        default_tuned = self.config.get('default_tuned_models', {})
        param_grid = self.config.get('param_grid', {})

        for model_name, model_config in default_tuned.items():
            model = model_config.get('model')
            if isinstance(model, str):
                try:
                    module = __import__('sklearn.ensemble' if model_name.startswith(('randomforest', 'GradientBoosting')) else
                                      'sklearn.svm' if model_name.startswith('SVR') else
                                      'sklearn.linear_model', fromlist=[model])
                    model_instance = getattr(module, model)()
                except (ImportError, AttributeError) as e:
                    self.logger.error(f"Failed to instantiate {model_name} from {model}: {str(e)}")
                    continue
            else:
                model_instance = model

            param_dist = model_config.get('param_dist', {}).copy()
            self.logger.debug(f"Initial param_dist for {model_name}: {param_dist}")

            if model_name in param_grid:
                for k, v in param_grid[model_name].items():
                    if isinstance(v, str):
                        if v.startswith('randint'):
                            match = re.match(r"randint\((\d+),\s*(\d+)\)", v)
                            if match:
                                low, high = map(int, match.groups())
                                param_dist[f'model__{k}'] = randint(low, high)
                        elif v.startswith('uniform'):
                            match = re.match(r"uniform\((\d*\.?\d+),\s*(\d*\.?\d+)\)", v)
                            if match:
                                low, high = map(float, match.groups())
                                param_dist[f'model__{k}'] = uniform(low, high)
                        else:
                            param_dist[f'model__{k}'] = v if isinstance(v, (list, str)) else [v]
                    else:
                        if k == 'max_depth' and v is None:
                            param_dist[f'model__{k}'] = [10, 20, 30]
                        else:
                            param_dist[f'model__{k}'] = v if isinstance(v, (list, str, randint, uniform)) else [v]
                self.logger.debug(f"Updated param_dist for {model_name} after param_grid: {param_dist}")

            tuned_models[model_name] = {'model': model_instance, 'param_dist': param_dist}

        return tuned_models

    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Splits data into training, validation, and test sets.

        Args:
        -----
        df (pd.DataFrame): The input DataFrame containing the cleaned data.

        Returns:
        --------
        Tuple[pd.DataFrame..., pd.Series...]: A tuple containing the training, validation, and test features and targets.
        """
        self.logger.info("Starting data splitting.")
        X = df.drop(columns=self.config["target_column"])
        y = df[self.config["target_column"]]
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=self.config["val_test_size"], random_state=self.config.get('random_state', 42))
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=self.config["val_size"], random_state=self.config.get('random_state', 42))
        self.logger.info(f"Data splitting completed. Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def train_and_evaluate_baseline_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                                        X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Train and evaluate baseline models from config.

        Returns:
        --------
        Tuple[dict, dict]: Trained models and their evaluation metrics.
        """
        self.logger.info("Starting model training and evaluation.")
        baseline_models = self.config.get('baseline_models', {})
        trained_models = {}
        evaluation_metrics = {}

        for name, model_str in baseline_models.items():
            try:
                # Improved mapping for spaced names
                if any(name.lower().startswith(x.lower()) for x in ['random forest', 'gradient boosting']):
                    module = __import__('sklearn.ensemble', fromlist=[model_str])
                elif name.lower().startswith('support vector'):
                    module = __import__('sklearn.svm', fromlist=[model_str])
                elif any(name.lower().startswith(x.lower()) for x in ['linear', 'lasso', 'ridge', 'elasticnet']):
                    module = __import__('sklearn.linear_model', fromlist=[model_str])
                else:
                    module = __import__('sklearn.linear_model', fromlist=[model_str])  # Default fallback
                model = getattr(module, model_str)()
                pipeline = Pipeline(steps=[('preprocessor', self.preprocessor), ('model', model)])
                pipeline.fit(X_train, y_train)
                trained_models[name] = pipeline
                y_val_pred = pipeline.predict(X_val)
                mse = mean_squared_error(y_val, y_val_pred)
                mae = mean_absolute_error(y_val, y_val_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_val, y_val_pred)
                rse = rmse / np.mean(y_val) if np.mean(y_val) != 0 else 0.0
                cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='r2')
                r2_sd = cv_scores.std() if len(cv_scores) > 1 else 0.0
                evaluation_metrics[name] = {'mse': float(mse), 'rmse': float(rmse), 'mae': float(mae), 'rse': float(rse), 'r2': float(r2), 'r2_sd': float(r2_sd)}
                self.logger.info("%s -> MSE: %.2f, MAE: %.2f, RMSE: %.2f, RSE: %.2f, R²: %.2f, R² SD: %.4f", name, mse, mae, rmse, rse, r2, r2_sd)
            except Exception as e:
                self.logger.error("Error evaluating %s: %s", name, str(e))
                continue

        return trained_models, evaluation_metrics

    def train_and_evaluate_tuned_models(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series
                                        ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Perform hyperparameter tuning for models from config and evaluate them.

        Returns:
        --------
        Tuple[dict, dict]: Tuned models and their evaluation metrics.
        """
        self.logger.info("Starting hyperparameter tuning and evaluation.")
        tuned_models = {}
        tuned_metrics = {}

        for name, model_config in self.tuned_models.items():
            pipeline = Pipeline(steps=[('preprocessor', self.preprocessor), ('model', model_config['model'])])
            param_dist = model_config.get('param_dist', {})
            self.logger.debug(f"Final param_dist for {name}: {param_dist}")
            random_search = RandomizedSearchCV(
                pipeline, param_distributions=param_dist, n_iter=self.config['tuning']['n_iter'],
                cv=self.config['tuning']['cv'], scoring=self.config['tuning']['scoring'],
                random_state=self.config['tuning']['random_state'], n_jobs=self.config['tuning'].get('n_jobs', -1),
                verbose=0, error_score='raise'
            )
            try:
                random_search.fit(X_train, y_train)
                y_val_pred = random_search.predict(X_val)
                mse = mean_squared_error(y_val, y_val_pred)
                mae = mean_absolute_error(y_val, y_val_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_val, y_val_pred)
                rse = rmse / np.mean(y_val) if np.mean(y_val) != 0 else 0.0
                cv_scores = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='r2')
                r2_sd = cv_scores.std() if len(cv_scores) > 1 else 0.0
                tuned_metrics[name] = {'mse': float(mse), 'rmse': float(rmse), 'mae': float(mae), 'rse': float(rse), 'r2': float(r2), 'r2_sd': float(r2_sd)}
                tuned_models[name] = random_search.best_estimator_
                self.logger.info("%s -> MSE: %.2f, MAE: %.2f, RMSE: %.2f, RSE: %.2f, R²: %.2f, R² SD: %.4f", name, mse, mae, rmse, rse, r2, r2_sd)
                self.logger.info("Best parameters for %s: %s", name, random_search.best_params_)
            except Exception as e:
                self.logger.error("Error evaluating %s: %s", name, str(e))
                continue

        self.logger.debug(f"Returning tuned_models: {tuned_models}")
        self.logger.debug(f"Returning tuned_metrics: {tuned_metrics}")
        return tuned_models, tuned_metrics

    def evaluate_final_model(self, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_name: str
                            ) -> Dict[str, float]:
        """
        Evaluate final model on test set and log metrics.

        Args:
        -----
        model (sklearn.pipeline.Pipeline): The trained model pipeline.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target variable (student final test score).
        model_name (str): Name of the model.

        Returns:
        --------
        Dict[str, float]: A dictionary containing evaluation metrics.
        """
        self.logger.info(f"Evaluating final model: {model_name} on test set.")
        
        y_test_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_test_pred)
        mae = mean_absolute_error(y_test, y_test_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_test_pred)
        rse = rmse / np.mean(y_test) if np.mean(y_test) != 0 else 0.0
        cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='r2')
        r2_sd = cv_scores.std() if len(cv_scores) > 1 else 0.0
        
        metrics = {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'rse': float(rse),
            'r2': float(r2),
            'r2_sd': float(r2_sd)
        }
        
        self.logger.info(f"{model_name} Test Metrics → MSE: {mse:.2f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}, "
                        f"RSE: {rse:.2f}, R²: {r2:.2f}, R² SD: {r2_sd:.4f}")
        
        return metrics