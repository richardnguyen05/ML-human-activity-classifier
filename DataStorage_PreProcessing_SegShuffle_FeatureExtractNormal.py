import pandas as pd
import numpy as np
import h5py
from scipy.stats import skew, kurtosis, entropy
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib

# List of CSV files
csv_files = ['data storage/labelled raw data/labelled_raw_data_1.csv', 'data storage/labelled raw data/labelled_raw_data_2.csv', 'data storage/labelled raw data/labelled_raw_data_3.csv', 'data storage/labelled raw data/labelled_raw_data_4.csv', 'data storage/labelled raw data/labelled_raw_data_5.csv', 'data storage/labelled raw data/labelled_raw_data_6.csv']

window_size = 5  # seconds
sampling_rate = 100  # Assuming 100 Hz sampling frequency

with h5py.File('data_storage.h5', 'w') as hdf:
    raw_data_group = hdf.create_group('raw_data')
    pre_processed_data_group = hdf.create_group('pre_processed_data')
    segmented_group = hdf.create_group('segmented_data')

    all_segments = []

    for i, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)
        df.columns = ['Time (s)', 'Linear Acceleration x (m/s^2)', 'Linear Acceleration y (m/s^2)',
                      'Linear Acceleration z (m/s^2)', 'Absolute acceleration (m/s^2)', 'Action']

        raw_data_group.create_dataset(f'dataset_{i + 1}', data=df.to_numpy())

        df = df.interpolate(method='linear').dropna()
        df[['Linear Acceleration x (m/s^2)', 'Linear Acceleration y (m/s^2)', 'Linear Acceleration z (m/s^2)']] = \
            df[['Linear Acceleration x (m/s^2)', 'Linear Acceleration y (m/s^2)', 'Linear Acceleration z (m/s^2)']].rolling(window=7, center=True).mean()
        df = df.dropna()

        pre_processed_data_group.create_dataset(f'dataset_{i + 1}', data=df.to_numpy())
        df.to_csv(f'data storage/preprocessed data/preprocessed_dataset_{i + 1}.csv', index=False, header=True)

        step = window_size * sampling_rate
        for j in range(0, len(df) - step, step):
            all_segments.append(df.iloc[j:j + step].to_numpy())

    np.random.shuffle(all_segments)
    split_index = int(len(all_segments) * 0.9)
    train_segments = all_segments[:split_index]
    test_segments = all_segments[split_index:]

    start_time = 0
    train_segments_with_new_timestamps = []
    for segment in train_segments:
        segment_df = pd.DataFrame(segment, columns=['Time (s)', 'Linear Acceleration x (m/s^2)',
                                                    'Linear Acceleration y (m/s^2)', 'Linear Acceleration z (m/s^2)',
                                                    'Absolute acceleration (m/s^2)', 'Action'])
        segment_df['Time (s)'] = np.arange(start_time, start_time + len(segment_df) * (1 / sampling_rate), 1 / sampling_rate)
        train_segments_with_new_timestamps.append(segment_df)
        start_time += window_size

    start_time = 0
    test_segments_with_new_timestamps = []
    for segment in test_segments:
        segment_df = pd.DataFrame(segment, columns=['Time (s)', 'Linear Acceleration x (m/s^2)',
                                                    'Linear Acceleration y (m/s^2)', 'Linear Acceleration z (m/s^2)',
                                                    'Absolute acceleration (m/s^2)', 'Action'])
        segment_df['Time (s)'] = np.arange(start_time, start_time + len(segment_df) * (1 / sampling_rate), 1 / sampling_rate)
        test_segments_with_new_timestamps.append(segment_df)
        start_time += window_size

    segmented_group.create_dataset('train_data', data=np.array(train_segments))
    segmented_group.create_dataset('test_data', data=np.array(test_segments))

    train_df = pd.concat(train_segments_with_new_timestamps, ignore_index=True)
    test_df = pd.concat(test_segments_with_new_timestamps, ignore_index=True)

    train_df.to_csv('data storage/train_data.csv', index=False, header=True)
    test_df.to_csv('data storage/test_data.csv', index=False, header=True)

    train_feature_list = []
    for segment_df in train_segments_with_new_timestamps:
        # Calculate all existing features
        features = {
            'mean': segment_df['Absolute acceleration (m/s^2)'].mean(),
            'std': segment_df['Absolute acceleration (m/s^2)'].std(),
            'skew': skew(segment_df['Absolute acceleration (m/s^2)']),
            'kurt': kurtosis(segment_df['Absolute acceleration (m/s^2)']),
            'rms': np.sqrt(np.mean(segment_df['Absolute acceleration (m/s^2)'] ** 2)),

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
        }

        # Calculate MAD for each axis (without using a separate function)
        features['mad'] = np.median(np.abs(segment_df['Absolute acceleration (m/s^2)'] - np.median(segment_df['Absolute acceleration (m/s^2)'])))

        # Calculate Jerk (difference in consecutive acceleration values)
        features['jerk'] = np.mean(np.diff(segment_df['Absolute acceleration (m/s^2)']) * 100)  # Scale by 100 for sampling rate

        # Add the timestamp for the window center (or first timestamp in the window)
        features['timestamp'] = segment_df['Time (s)'].iloc[0]

        features['action'] = segment_df['Action'].iloc[0]

        # Reorder columns so that timestamp comes first and action comes second
        feature_df = pd.DataFrame([features])
        feature_df = feature_df[['timestamp', 'action', 'mean','std',
                                 'skew', 'kurt', 'rms', 'mad', 'jerk',
                                 'energy','entropy','p2p','zcr','dominant_freq',
                                 'spectral_entropy', 'autocorr']]

        train_feature_list.append(feature_df)

    train_feature_df = pd.concat(train_feature_list, ignore_index=True)

    test_feature_list = []
    for segment_df in test_segments_with_new_timestamps:
        # Calculate all existing features
        features = {
            'mean': segment_df['Absolute acceleration (m/s^2)'].mean(),
            'std': segment_df['Absolute acceleration (m/s^2)'].std(),
            'skew': skew(segment_df['Absolute acceleration (m/s^2)']),
            'kurt': kurtosis(segment_df['Absolute acceleration (m/s^2)']),
            'rms': np.sqrt(np.mean(segment_df['Absolute acceleration (m/s^2)'] ** 2)),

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
        }

        # Calculate MAD for each axis
        features['mad'] = np.median(np.abs(segment_df['Absolute acceleration (m/s^2)'] - np.median(segment_df['Absolute acceleration (m/s^2)'])))

        # Calculate Jerk for each axis
        features['jerk'] = np.mean(np.diff(segment_df['Absolute acceleration (m/s^2)']) * 100)  # Scale by 100

        # Add the timestamp for the window center (or first timestamp in the window)
        features['timestamp'] = segment_df['Time (s)'].iloc[0]

        features['action'] = segment_df['Action'].iloc[0]

        # Reorder columns so that timestamp comes first
        feature_df = pd.DataFrame([features])
        feature_df = feature_df[['timestamp', 'action', 'mean','std',
                                 'skew', 'kurt', 'rms', 'mad', 'jerk',
                                 'energy','entropy','p2p','zcr','dominant_freq',
                                 'spectral_entropy', 'autocorr']]

        test_feature_list.append(feature_df)

    test_feature_df = pd.concat(test_feature_list, ignore_index=True)

    # Normalize the features (excluding the timestamp column)
    scaler = MinMaxScaler()
    normalized_train_features = scaler.fit_transform(train_feature_df.drop(columns=['timestamp', 'action']))

    joblib.dump(scaler, "scaler.pkl")
    scaler = joblib.load("scaler.pkl")

    normalized_test_features = scaler.transform(test_feature_df.drop(columns=['timestamp', 'action']))

    # Re-add the timestamp column after normalization
    normalized_train_df = pd.DataFrame(normalized_train_features, columns=train_feature_df.columns[2:])
    normalized_train_df['timestamp'] = train_feature_df['timestamp'].values
    normalized_train_df['action'] = train_feature_df['action'].values

    normalized_test_df = pd.DataFrame(normalized_test_features, columns=test_feature_df.columns[2:])
    normalized_test_df['timestamp'] = test_feature_df['timestamp'].values
    normalized_test_df['action'] = test_feature_df['action'].values


    # Reorder columns so that timestamp is the first column and action is in second column
    normalized_train_df = normalized_train_df[
        ['timestamp', 'action'] + [col for col in normalized_train_df.columns if col not in ['timestamp', 'action']]]
    normalized_test_df = normalized_test_df[
        ['timestamp', 'action'] + [col for col in normalized_test_df.columns if col not in ['timestamp', 'action']]]

    normalized_train_df.to_csv("data storage/normalized_train_extracted_features.csv", index=False)
    normalized_test_df.to_csv("data storage/normalized_test_extracted_features.csv", index=False)

    print("Scaler saved as scaler.pkl")

print("Processing complete.")
