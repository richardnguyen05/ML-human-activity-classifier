import pandas as pd
import numpy as np
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.stats import skew, kurtosis, entropy
from scipy.signal import welch
import os

# Function to calculate Median Absolute Deviation (MAD)
def calculate_mad(series):
    return np.median(np.abs(series - np.median(series)))

# Function to calculate Jerk (mean absolute difference scaled)
def calculate_jerk(series):
    return np.mean(np.diff(series) * 100)

# Load the trained model
model = joblib.load('logistic_regression_model.pkl')

# Function to process input data and extract features
def process_data(file_path):
    df = pd.read_csv(file_path)

    window_size = 5  # seconds
    sampling_rate = 100  # Assuming 100 Hz sampling frequency
    step = window_size * sampling_rate

    feature_list = []
    timestamps = []

    for i in range(0, len(df) - step, step):
        segment_df = df.iloc[i:i + step]
        timestamps.append(segment_df['Time (s)'].iloc[0])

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

        }
        feature_list.append(pd.DataFrame([features]))

    feature_df = pd.concat(feature_list, ignore_index=True)
    return feature_df, timestamps

# Function to classify and visualize
def classify_and_visualize(file_path):
    try:
        features, timestamps = process_data(file_path)

        # Normalize features
        scaler = joblib.load("scaler.pkl")
        normalized_features = scaler.transform(features)

        # Predict actions
        predictions = model.predict(normalized_features)

        # Create output DataFrame
        output_df = pd.DataFrame({'timestamp': timestamps, 'action': predictions})

        # Plot results
        fig, ax = plt.subplots()
        ax.step(output_df['timestamp'], output_df['action'], marker='o', linestyle='-', color='b')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Action (0 = Walking, 1 = Jumping)')
        ax.set_title('Predicted Actions')
        ax.grid(True)

        output_df['action'] = output_df['action'].replace({1: "Jumping", 0: "Walking"})
        output_file = os.path.splitext(file_path)[0] + "_labeled.csv"
        output_df.to_csv(output_file, index=False)

        # Display plot in GUI
        canvas = FigureCanvasTkAgg(fig, master=main_frame)
        canvas.get_tk_widget().pack()
        canvas.draw()

        # Enable download button
        download_button.config(state=tk.NORMAL)
        download_button.file_path = output_file

        messagebox.showinfo("Success", f"Labeled CSV saved as:\n{output_file}")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# Function to browse file
def browse_file():
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if file_path:
        classify_and_visualize(file_path)

# Function to download labeled CSV
def download_file():
    if hasattr(download_button, 'file_path'):
        dest_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if dest_path:
            os.rename(download_button.file_path, dest_path)
            messagebox.showinfo("Download", "File saved successfully!")

# GUI Setup
root = tk.Tk()
root.title("Jump or Walk Classifier")
root.state('zoomed')
root.configure(bg="#2C2F33")

main_frame = tk.Frame(root, padx=40, pady=40, bg="#2C2F33")
main_frame.pack(expand=True, fill="both")

title = tk.Label(main_frame, text="CSV Classifier for Jumping/Walking", font=("Helvetica", 22, "bold"), bg="#2C2F33", fg="white")
title.pack(pady=20)

desc = tk.Label(main_frame, text="Upload a CSV file to classify movement data into 'Walking' or 'Jumping'", font=("Helvetica", 14), bg="#2C2F33", fg="white")
desc.pack(pady=10)

browse_button = tk.Button(main_frame, text="📁 Browse CSV", font=("Helvetica", 14), bg="#4CAF50", fg="white", command=browse_file, padx=20, pady=10)
browse_button.pack(pady=20)

download_button = tk.Button(main_frame, text="💾 Download CSV", font=("Helvetica", 14), bg="#008CBA", fg="white", command=download_file, padx=20, pady=10, state=tk.DISABLED)
download_button.pack(pady=10)

root.mainloop()