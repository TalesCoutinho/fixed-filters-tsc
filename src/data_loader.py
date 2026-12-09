import os
from aeon.datasets import load_classification
from sklearn.preprocessing import LabelEncoder
import numpy as np

def load_ucr_dataset(dataset_name, extract_path="data/"):
    """
    Loads a UCR classification dataset using aeon.
    Transposes the data to be in shape (n_samples, n_timesteps, n_channels)
    which is the standard format for TensorFlow/Keras Conv1D.
    """
    try:
        # 1. Tentar ler do repositório offline local baixado pelo usuário (.tsv)
        local_dir = f"sets/UCRArchive_2018/{dataset_name}"
        train_file = os.path.join(local_dir, f"{dataset_name}_TRAIN.tsv")
        test_file = os.path.join(local_dir, f"{dataset_name}_TEST.tsv")
        
        if os.path.exists(train_file) and os.path.exists(test_file):
            import pandas as pd
            df_train = pd.read_csv(train_file, sep='\t', header=None)
            df_test = pd.read_csv(test_file, sep='\t', header=None)
            
            y_train = df_train.iloc[:, 0].values
            X_train = df_train.iloc[:, 1:].values
            
            y_test = df_test.iloc[:, 0].values
            X_test = df_test.iloc[:, 1:].values
            
            X_train = np.nan_to_num(X_train, nan=0.0)
            X_test = np.nan_to_num(X_test, nan=0.0)
            
            X_train = np.expand_dims(X_train, axis=-1).astype('float32')
            X_test = np.expand_dims(X_test, axis=-1).astype('float32')
            
            le = LabelEncoder()
            y_train = le.fit_transform(y_train)
            y_test = le.transform(y_test)
            
            return X_train, y_train, X_test, y_test, le.classes_
            
        # 2. Se não existir offline, faz o download usando o aeon
        X_train, y_train = load_classification(dataset_name, split="train", extract_path=extract_path)
        X_test, y_test = load_classification(dataset_name, split="test", extract_path=extract_path)
        
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        
        # Check if dataset is variable length (returned as a list in aeon)
        if isinstance(X_train, list):
            # Items in list are (n_channels, n_timepoints)
            # Transpose each to (n_timepoints, n_channels) before padding
            X_train = [x.T for x in X_train]
            X_test = [x.T for x in X_test]
            
            # Combine them to find the absolute global max length across train and test
            num_train = len(X_train)
            combined = pad_sequences(X_train + X_test, padding='post', dtype='float32')
            
            X_train = combined[:num_train]
            X_test = combined[num_train:]
        else:
            # It's a standard 3D numpy array: (n_instances, n_channels, n_timepoints)
            # Keras Conv1D expects: (n_instances, n_timepoints, n_channels)
            X_train = np.transpose(X_train, (0, 2, 1))
            X_test = np.transpose(X_test, (0, 2, 1))
            
        # Handle Missing Values (NaNs) by converting them to 0.0
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0)
        
        # Encode labels to integers
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)
        
        return X_train, y_train, X_test, y_test, le.classes_
    except Exception as e:
        print(f"Error loading dataset {dataset_name}: {e}")
        return None, None, None, None, None

if __name__ == "__main__":
    # Quick test
    print("Testing data loader on 'Chinatown' dataset...")
    X_train, y_train, X_test, y_test, classes = load_ucr_dataset("Chinatown")
    if X_train is not None:
        print(f"X_train shape: {X_train.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"Number of classes: {len(classes)}")
