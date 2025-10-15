import pandas as pd
import numpy as np
import joblib
from scipy.stats import skew, kurtosis, entropy
from scipy.signal import welch

# Function to calculate Median Absolute Deviation (MAD)
def calculate_mad(series):
    return np.median(np.abs(series - np.median(series)))


# Function to calculate Jerk (mean absolute difference scaled)
def calculate_jerk(series):
    return np.mean(np.abs(np.diff(series))) * 100


# Load the trained model
model = joblib.load('logistic_regression_model.pkl')


# Function to process input data and extract features
def process_data(file_path, labeled=False):
    df = pd.read_csv(file_path)

    # Ensure correct column names
    columns = ['Time (s)', 'Linear Acceleration x (m/s^2)', 'Linear Acceleration y (m/s^2)',
               'Linear Acceleration z (m/s^2)', 'Absolute acceleration (m/s^2)']
    if labeled:
        columns.append('Action')
    df.columns = columns

    window_size = 5  # seconds
    sampling_rate = 100  # Assuming 100 Hz sampling frequency
    step = window_size * sampling_rate

    feature_list = []

    for i in range(0, len(df) - step, step):
        segment_df = df.iloc[i:i + step]

        features = {
            'mean': segment_df['Absolute acceleration (m/s^2)'].mean(),
            'std': segment_df['Absolute acceleration (m/s^2)'].std(),
            'skew': skew(segment_df['Absolute acceleration (m/s^2)']),
            'kurt': kurtosis(segment_df['Absolute acceleration (m/s^2)']),
            'rms': np.sqrt(np.mean(segment_df['Absolute acceleration (m/s^2)'] ** 2)),
            'mad': calculate_mad(segment_df['Absolute acceleration (m/s^2)']),
            'jerk': calculate_jerk(segment_df['Absolute acceleration (m/s^2)']),
            'energy': np.sum(segment_df['Absolute acceleration (m/s^2)'] ** 2),
            'entropy': entropy(np.histogram(segment_df['Absolute acceleration (m/s^2)'], bins=10, density=True)[0]),
            'p2p': np.ptp(segment_df['Absolute acceleration (m/s^2)']),
            'zcr': np.sum(np.diff(np.sign(segment_df['Absolute acceleration (m/s^2)'])) != 0),

            'dominant_freq': np.fft.rfftfreq(len(segment_df), d=sampling_rate)[
                np.argmax(np.abs(np.fft.rfft(segment_df['Absolute acceleration (m/s^2)'])))]
            if len(segment_df) > 1 else 0,

            'spectral_entropy': entropy(welch(segment_df['Absolute acceleration (m/s^2)'], fs=sampling_rate)[1]),
            'autocorr': np.corrcoef(segment_df['Absolute acceleration (m/s^2)'][:-1],
                                    segment_df['Absolute acceleration (m/s^2)'][1:])[0, 1] if len(
                segment_df) > 1 else 0,


            'timestamp': segment_df['Time (s)'].iloc[0]  # First timestamp in window
        }

        if labeled:
            features['action'] = segment_df['Action'].iloc[0]

        feature_list.append(pd.DataFrame([features]))

    return pd.concat(feature_list, ignore_index=True)


# Process input data
input_features = process_data('classifier accuracy/accuracy_input_data.csv')
labelled_features = process_data('classifier accuracy/accuracy_labelled_data.csv', labeled=True)

# Normalize features (excluding timestamp and action)
scaler = joblib.load("scaler.pkl")
normalized_input_features = scaler.transform(input_features.drop(columns=['timestamp']))

# Predict actions
predictions = model.predict(normalized_input_features)
input_features['action'] = predictions

# Save output data
input_features.to_csv('classifier accuracy/accuracy_output_data.csv', index=False)

# Evaluate classifier
merged_df = labelled_features.merge(input_features[['timestamp', 'action']], on='timestamp',
                                    suffixes=('_true', '_pred'))
accuracy = np.mean(merged_df['action_true'] == merged_df['action_pred'])

# Save evaluation results
merged_df['match'] = merged_df['action_true'] == merged_df['action_pred']
merged_df = merged_df[['match', 'action_true', 'action_pred', 'timestamp'] + [col for col in merged_df.columns if col not in ['match', 'action_true', 'action_pred', 'timestamp']]]
merged_df.to_csv('classifier accuracy/classification_evaluation.csv', index=False)

normalized_input_features = pd.DataFrame(normalized_input_features, columns=input_features.columns[2:])
normalized_input_features.to_csv('classifier accuracy/accuracy_normalized_features_data.csv', index=False)

print(f"Classification complete. Output saved to accuracy_output_data.csv")
print(f"Evaluation complete. Accuracy: {accuracy:.2%}")
