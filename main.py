# Standard library imports
import logging
import os

# Third-party imports
import pandas as pd
import yaml
from sklearn.utils._testing import ignore_warnings

# Local application/library specific imports
from src.data_prep import DataPrep
from src.model_training import ModelTraining

# Configure logging manually
logger = logging.getLogger('student_project')
logger.setLevel(logging.DEBUG)

# Create file handler
fh = logging.FileHandler('training.log', mode='w')
fh.setLevel(logging.DEBUG)

# Create console handler
ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)

# Create formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
ch.setFormatter(formatter)

# Add handlers to logger
logger.addHandler(fh)
logger.addHandler(ch)

# Clear root logger handlers and set to CRITICAL to avoid interference
logging.getLogger('').handlers = []
logging.getLogger('').setLevel(logging.CRITICAL)

@ignore_warnings(category=Warning)
def main():
    logger.info("Starting main execution")
    
    # Configuration file path
    config_path = "./src/config.yaml"
    logger.debug(f"Loading config from {config_path}")
    try:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        logger.info("Config loaded successfully")
    except FileNotFoundError:
        logger.error(f"Config file not found at {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing config file: {e}")
        raise
    
    # Load CSV file
    logger.debug(f"Loading CSV from {config['file_path']}")
    try:
        df = pd.read_csv(config["file_path"])
        logger.info(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except FileNotFoundError:
        logger.error(f"Data file not found at {config['file_path']}")
        raise
    except pd.errors.EmptyDataError:
        logger.error("Data file is empty")
        raise
    
    # Run data preparation
    logger.debug("Initializing DataPrep")
    try:
        data_prep = DataPrep(config)
        logger.info("DataPrep initialized")
        logger.debug("Starting clean_data")
        cleaned_df = data_prep.clean_data(df)
        logger.info(f"Data cleaning completed: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} columns")
    except Exception as e:
        logger.error(f"Error in data preparation: {e}")
        raise

    # Model training
    logger.debug("Initializing ModelTraining")
    try:
        model_training = ModelTraining(config, data_prep.preprocessor)
        logger.info("ModelTraining initialized")
    except Exception as e:
        logger.error(f"Error initializing ModelTraining: {e}")
        raise
    
    # Split data
    logger.debug("Starting split_data")
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = model_training.split_data(cleaned_df)
        logger.info(f"Data split: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")
    except Exception as e:
        logger.error(f"Error in data splitting: {e}")
        raise
    
    # Train and evaluate baseline models
    logger.debug("Starting train_and_evaluate_baseline_models")
    try:
        baseline_models, baseline_metrics = model_training.train_and_evaluate_baseline_models(X_train, y_train, X_val, y_val)
        logger.info("Baseline models trained and evaluated")
    except Exception as e:
        logger.error(f"Error in baseline model evaluation: {e}")
        raise
    
    # Train and evaluate tuned models
    logger.debug("Starting train_and_evaluate_tuned_models")
    try:
        tuned_models, tuned_metrics = model_training.train_and_evaluate_tuned_models(X_train, y_train, X_val, y_val)
        logger.info("Tuned models trained and evaluated")
    except Exception as e:
        logger.error(f"Error in tuned model evaluation: {e}")
        raise
    
    # [Add final model evaluation if needed]

if __name__ == "__main__":
    main()