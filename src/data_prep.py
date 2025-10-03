# Import necessary libraries
from typing import Dict, Any
import logging

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression

class DataPrep:
    """
    A class used to clean and preprocess data (in this case student score data).

    Attributes:
    -----------
    config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
    preprocessor (ColumnTransformer): A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataPrep class with config.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
        """
        self.config = config
        self.logger = logging.getLogger('student_project')  # Use global logger
        self.preprocessor = self._create_preprocessor()

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the input DataFrame by performing several preprocessing steps.
        
        Args:
        -----
        df (pd.DataFrame): The input raw data.
            
        Returns:
        --------
        pd.DataFrame: Cleaned DataFrame.
        """
        self.logger.info("Starting data cleaning.")
        # Create time_asleep feature with default columns if not in config
        df = self._create_time_asleep(df, self.config.get('sleep_col', 'sleep_time'), self.config.get('wake_col', 'wake_time'))
        # Standardize CCA with default mapping if not in config
        df = self._standardize_cca(df, self.config.get('cca_column', 'CCA'), self.config.get('cca_mapping', {
            'Clubs': 'Clubs', 'Sports': 'Sports', 'Arts': 'Arts', 'CLUBS': 'Clubs', 'NONE': 'None', 'ARTS': 'Arts', 'SPORTS': 'Sports'
        }))
        df = self._fill_missing_CCA(df)
        # Fill missing values in target column with median
        df[self.config['target_column']] = df[self.config['target_column']].fillna(df[self.config['target_column']].median())
        
        # Validate and log invalid_ages with default if not in config
        invalid_ages = self.config.get('invalid_ages', [-5, -4])
        self.logger.debug(f"Config invalid_ages: {invalid_ages}")
        if invalid_ages is None or not isinstance(invalid_ages, (list, tuple)):
            raise ValueError(f"invalid_ages in config must be a list or tuple, got {invalid_ages}")
        
        df = df[~df['age'].isin(invalid_ages)]
        df = self._fill_missing_attendance(df)
        # Convert specific ages with default mapping if not in config
        age_mapping = self.config.get('age_mapping', {5: 15, 6: 16})
        df['age'] = df['age'].replace(age_mapping)
        # Create new features (bin_hours_edges and labels not in config, using defaults or removing if unused)
        df = self._create_new_features(df)
        # Convert all nominal features to strings to ensure uniformity, only for existing columns
        existing_nominal_cols = [col for col in self.config['nominal_features'] if col in df.columns]
        for col in existing_nominal_cols:
            df[col] = df[col].astype(str)
        # Apply tuition mapping with default if not in config
        df['tuition'] = df['tuition'].replace(self.config.get('tuition_mapping', {'Y': 'Yes', 'N': 'No'}))
        # Drop columns with default list if not in config
        df = df.drop(columns=self.config.get('drop_columns', ['sleep_time', 'wake_time', 'index', 'student_id', 'gender', 'mode_of_transport', 'bag_color']), errors='ignore')
        self.logger.info("Data cleaning completed.")
        return df

    def _create_preprocessor(self) -> ColumnTransformer:
        """
        Creates preprocessor pipeline to transform numerical, nominal, and ordinal features.

        Returns:
        --------
        ColumnTransformer: A preprocessor pipeline.
        """
        # Transformer pipelines
        numerical_transformer = Pipeline(steps=[('scaler', StandardScaler())])
        nominal_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=float))])  # Changed to float
        # Combine transformers into a ColumnTransformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.config['numerical_features']),
                ('nom', nominal_transformer, self.config['nominal_features']),
            ],
            remainder="drop",  # Drop unlisted columns instead of passthrough
        )
        return preprocessor
    
    @staticmethod
    def _create_time_asleep(df, sleep_col='sleep_time', wake_col='wake_time') -> pd.DataFrame:
        """
        Calculate time asleep in hours from sleep and wake times, adjusting for overnight sleep.
        
        Parameters:
        - df (pd.DataFrame): Input DataFrame containing sleep and wake time columns.
        - sleep_col (str): Name of the column with sleep times.
        - wake_col (str): Name of the column with wake times.
        
        Returns:
        - pd.DataFrame: DataFrame with added 'time_asleep' column in hours.
        """
        # Convert to datetime (assuming time format like '22:30' or '06:45')
        df[sleep_col] = pd.to_datetime(df[sleep_col], format='%H:%M', errors='coerce')
        df[wake_col] = pd.to_datetime(df[wake_col], format='%H:%M', errors='coerce')

        # Adjust for overnight sleep (e.g., sleep at 22:00, wake at 06:00)
        df[wake_col] = df.apply(
            lambda row: row[wake_col] + pd.Timedelta(days=1) if row[wake_col] < row[sleep_col] else row[wake_col],
            axis=1
        )

        # Calculate time asleep in hours, handling NaT
        df['time_asleep'] = df.apply(
            lambda row: (row[wake_col] - row[sleep_col]).total_seconds() / 3600 if pd.notnull(row[wake_col]) and pd.notnull(row[sleep_col]) else np.nan,
            axis=1
        )
        return df
    
    @staticmethod
    def _standardize_cca(df, column='CCA', mapping=None) -> pd.DataFrame:
        """
        Standardize the values in the specified column using a provided mapping dictionary.
        
        Parameters:
        - df (pd.DataFrame): Input DataFrame containing the column to standardize.
        - column (str): Name of the column to standardize.
        - mapping (dict): Dictionary mapping old values to standardized values.
        
        Returns:
        - pd.DataFrame: DataFrame with the standardized column.
        """
        # Default CCA mapping if none provided
        default_mapping = {
            'Clubs': 'Clubs', 'Sports': 'Sports', 'Arts': 'Arts', 'CLUBS': 'Clubs', 'NONE': 'None', 'ARTS': 'Arts', 'SPORTS': 'Sports'
        }
        mapping = mapping or default_mapping
        
        # Apply the mapping to the specified column
        df[column] = df[column].map(mapping).fillna('None')  # Fill NaN with 'None' as fallback
        
        return df

    def _fill_missing_CCA(self, df) -> pd.DataFrame:
        """
        Impute missing values in the CCA column and related numeric columns using KNNImputer.
        Encodes CCA to numeric values, imputes, then decodes back to categories.
        
        Parameters:
        - df (pd.DataFrame): Input DataFrame containing 'CCA' and numeric columns for imputation.
        
        Returns:
        - pd.DataFrame: DataFrame with imputed 'CCA' values and updated original DataFrame.
        """
        # Define imputation columns with default if not in config
        impute_cols = self.config.get('impute_cols', ['final_test', 'number_of_siblings', 'n_male', 'n_female', 'hours_per_week', 'time_asleep'])
        df_impute = df[impute_cols + [self.config.get('cca_column', 'CCA')]]

        # Encode CCA to numeric (Clubs=0, Sports=1, Arts=2, None=3) for KNN
        cca_encode = {'Clubs': 0, 'Sports': 1, 'Arts': 2, 'None': 3}
        df_impute['CCA_encoded'] = df_impute[self.config.get('cca_column', 'CCA')].map(cca_encode)

        # Prepare data for KNN (numeric features + encoded target)
        knn_data = df_impute[impute_cols + ['CCA_encoded']]

        # Apply KNNImputer with configurable n_neighbors
        imputer = KNNImputer(n_neighbors=self.config.get('knn_neighbors', 5))
        df_impute_filled = pd.DataFrame(
            imputer.fit_transform(knn_data),
            columns=impute_cols + ['CCA_encoded'],
            index=df_impute.index
        )

        # Decode back to categories (round to nearest int, clip to 0-3)
        cca_decode = {0: 'Clubs', 1: 'Sports', 2: 'Arts', 3: 'None'}
        df_impute_filled['CCA_imputed'] = df_impute_filled['CCA_encoded'].clip(0, 3).round().astype(int).map(cca_decode)

        # Update original df
        df[self.config.get('cca_column', 'CCA')] = df_impute_filled['CCA_imputed']

        # Log verification
        self.logger.info("Post-Imputation CCA Counts:")
        self.logger.info(df[self.config.get('cca_column', 'CCA')].value_counts().to_string())
        self.logger.info(f"\nImputation Success: No missing CCA left: {df[self.config.get('cca_column', 'CCA')].isnull().sum()}")

        return df
    
    def _fill_missing_attendance(self, df) -> pd.DataFrame:
        """
        Impute missing values in the 'attendance_rate' column using a linear regression model
        trained on 'time_asleep' as the feature.
        
        Parameters:
        - df (pd.DataFrame): Input DataFrame containing 'attendance_rate' and 'time_asleep' columns.
        
        Returns:
        - pd.DataFrame: DataFrame with imputed 'attendance_rate' values.
        """
        # Split data into training (non-missing) and missing subsets
        train_data = df[df['attendance_rate'].notnull()].copy()
        missing_data = df[df['attendance_rate'].isnull()].copy()

        # Prepare features (X) and target (y) for training
        X_train = train_data[[self.config.get('attendance_feature', 'time_asleep')]].values
        y_train = train_data['attendance_rate'].values

        # Train linear regression model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predict missing attendance_rate values
        X_missing = missing_data[[self.config.get('attendance_feature', 'time_asleep')]].values
        predicted_attendance = model.predict(X_missing)

        # Round predictions to nearest whole number
        rounded_attendance = np.round(predicted_attendance)

        # Impute the missing values into the original DataFrame
        df.loc[df['attendance_rate'].isnull(), 'attendance_rate'] = rounded_attendance

        # Log verification
        self.logger.info("Missing attendance_rate after imputation: %d", df['attendance_rate'].isnull().sum())
        self.logger.info("Imputed attendance_rate stats:\n%s", df['attendance_rate'].describe().to_string())

        return df
    
    def _create_new_features(self, df) -> pd.DataFrame:
        """
        Create new features based on existing columns for enhanced modeling.
        
        Parameters:
        - df (pd.DataFrame): Input DataFrame containing required columns.
        
        Returns:
        - pd.DataFrame: DataFrame with new features added.
        """
        # Use default bin_edges and labels since they are not in the simplified config
        bin_edges = [-1e9, 5, 10, 1e9]
        self.logger.debug(f"Using default bin_edges: {bin_edges}")
        bin_labels = ['<5', '5–10', '>10']
        df['bin_hours'] = pd.cut(df['hours_per_week'], bins=bin_edges, labels=bin_labels)
        # Create hours_squared feature
        df['hours_squared'] = df['hours_per_week'] ** 2
        # Create new feature attendance_squared
        df['attendance_squared'] = df['attendance_rate'] ** 2
        # Create attendance_x_hours feature
        df['attendance_x_hours'] = df['attendance_rate'] * df['hours_per_week']
        # Create attendance_x_hours_sleep feature
        df['attendance_x_hours_sleep'] = df['attendance_rate'] * df['hours_per_week'] * df['time_asleep']

        self.logger.info("New features created: bin_hours, hours_squared, attendance_squared, attendance_x_hours, attendance_x_hours_sleep")
        return df