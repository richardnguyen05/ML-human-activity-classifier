import pandas as pd

input_files = ['input/unlabelled_raw_data_6.csv']
output_files = ['data storage/labelled raw data/labelled_raw_data_6.csv']
time_column = 'Time (s)'

for input_file, output_file in zip(input_files, output_files):
    df = pd.read_csv(input_file)

    if time_column not in df.columns:
        raise ValueError(f"Time column '{time_column}' not found in {input_file}")

    df[time_column] = pd.to_numeric(df[time_column], errors='coerce')
    df = df.dropna(subset=[time_column])
    df = df.sort_values(by=time_column)

    # Label entire dataset as "jumping" (0)
    df['Action'] = '1'  # 0 represents jumping

    df.to_csv(output_file, index=False)
    print(f"Processed {input_file} -> {output_file}")
