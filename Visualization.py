import pandas as pd
import matplotlib.pyplot as plt

# Define file paths
raw_files = ['data storage/labelled raw data/labelled_raw_data_1.csv', 'data storage/labelled raw data/labelled_raw_data_2.csv', 'data storage/labelled raw data/labelled_raw_data_3.csv']
preprocessed_files = ["data storage/preprocessed data/preprocessed_dataset_1.csv", "data storage/preprocessed data/preprocessed_dataset_2.csv", "data storage/preprocessed data/preprocessed_dataset_3.csv"]
metadata_files = ["input/device_data_1.csv", "input/device_data_2.csv", "input/device_data_3.csv"]

train_file = "data storage/train_data.csv"
test_file = "data storage/test_data.csv"

for i, (raw_file, preprocessed_file, metadata_file) in enumerate(zip(raw_files, preprocessed_files, metadata_files), start=1):
    # Load data
    raw_data = pd.read_csv(raw_file)
    preprocessed_data = pd.read_csv(preprocessed_file)

    # Load metadata and extract 'deviceModel'
    metadata = pd.read_csv(metadata_file)
    device_model = metadata.loc[metadata['property'] == 'deviceModel', 'value'].values[0]

    # Raw vs Preprocessed Acceleration
    plt.figure(figsize=(12, 6))
    plt.plot(raw_data['Time (s)'], raw_data['Absolute acceleration (m/s^2)'], label=f'Raw Data {i}', color='blue', alpha=0.7)
    plt.plot(preprocessed_data['Time (s)'], preprocessed_data['Absolute acceleration (m/s^2)'], label=f'Pre-processed Data {i}', color='red', alpha=0.7)
    plt.title(f'Raw vs Pre-processed Absolute Acceleration (Dataset {i})')
    plt.suptitle(f'Device Model: {device_model}', fontsize=10, color='gray')
    plt.xlabel('Time (s)')
    plt.ylabel('Absolute Acceleration (m/s²)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Subplots for Raw Data
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(raw_data['Time (s)'], raw_data['Linear Acceleration x (m/s^2)'], color='red')
    axes[0].set_ylabel("X (m/s²)")
    axes[1].plot(raw_data['Time (s)'], raw_data['Linear Acceleration y (m/s^2)'], color='green')
    axes[1].set_ylabel("Y (m/s²)")
    axes[2].plot(raw_data['Time (s)'], raw_data['Linear Acceleration z (m/s^2)'], color='blue')
    axes[2].set_ylabel("Z (m/s²)")
    axes[3].plot(raw_data['Time (s)'], raw_data['Absolute acceleration (m/s^2)'], color='black')
    axes[3].set_ylabel("Absolute (m/s²)")
    axes[3].set_xlabel("Time (s)")
    fig.suptitle(f"Raw Data {i}: X, Y, Z, and Absolute Acceleration\nDevice Model: {device_model}", fontsize=10, color='gray')
    plt.tight_layout()
    plt.show()

    # Subplots for Preprocessed Data
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(preprocessed_data['Time (s)'], preprocessed_data['Linear Acceleration x (m/s^2)'], color='red')
    axes[0].set_ylabel("X (m/s²)")
    axes[1].plot(preprocessed_data['Time (s)'], preprocessed_data['Linear Acceleration y (m/s^2)'], color='green')
    axes[1].set_ylabel("Y (m/s²)")
    axes[2].plot(preprocessed_data['Time (s)'], preprocessed_data['Linear Acceleration z (m/s^2)'], color='blue')
    axes[2].set_ylabel("Z (m/s²)")
    axes[3].plot(preprocessed_data['Time (s)'], preprocessed_data['Absolute acceleration (m/s^2)'], color='black')
    axes[3].set_ylabel("Absolute (m/s²)")
    axes[3].set_xlabel("Time (s)")
    fig.suptitle(f"Pre-processed Data {i}: X, Y, Z, and Absolute Acceleration\nDevice Model: {device_model}", fontsize=10, color='gray')
    plt.tight_layout()
    plt.show()

# Load Train & Test Data
train_data = pd.read_csv(train_file)
test_data = pd.read_csv(test_file)

# Plot Train Data
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
axes[0].plot(train_data['Time (s)'], train_data['Linear Acceleration x (m/s^2)'], color='red')
axes[0].set_ylabel("X (m/s²)")
axes[1].plot(train_data['Time (s)'], train_data['Linear Acceleration y (m/s^2)'], color='green')
axes[1].set_ylabel("Y (m/s²)")
axes[2].plot(train_data['Time (s)'], train_data['Linear Acceleration z (m/s^2)'], color='blue')
axes[2].set_ylabel("Z (m/s²)")
axes[3].plot(train_data['Time (s)'], train_data['Absolute acceleration (m/s^2)'], color='black')
axes[3].set_ylabel("Absolute (m/s²)")
axes[3].set_xlabel("Time (s)")
fig.suptitle("Train Data: X, Y, Z, and Absolute Acceleration", fontsize=10, color='gray')
plt.tight_layout()
plt.show()

# Plot Test Data
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
axes[0].plot(test_data['Time (s)'], test_data['Linear Acceleration x (m/s^2)'], color='red')
axes[0].set_ylabel("X (m/s²)")
axes[1].plot(test_data['Time (s)'], test_data['Linear Acceleration y (m/s^2)'], color='green')
axes[1].set_ylabel("Y (m/s²)")
axes[2].plot(test_data['Time (s)'], test_data['Linear Acceleration z (m/s^2)'], color='blue')
axes[2].set_ylabel("Z (m/s²)")
axes[3].plot(test_data['Time (s)'], test_data['Absolute acceleration (m/s^2)'], color='black')
axes[3].set_ylabel("Absolute (m/s²)")
axes[3].set_xlabel("Time (s)")
fig.suptitle("Test Data: X, Y, Z, and Absolute Acceleration", fontsize=10, color='gray')
plt.tight_layout()
plt.show()
