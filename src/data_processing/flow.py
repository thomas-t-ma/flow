# from FlowCytometryTools import FCMeasurement      # version incompatibility
import FlowCal
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split


# sample = FCMeasurement(ID='Test Sample', datafile='data/MM.fcs')
# data = sample.data  # This is a pandas DataFrame

def download():
    metadata = pd.read_csv('data/metadata.csv')

    directory = './data/'
    all_data = []

    for filename in os.listdir(directory):
        if filename.endswith('.fcs'):
            path = os.path.join(directory, filename)
            try:
                fcs = FlowCal.io.FCSData(path)
                arr = np.array(fcs, dtype=np.float32)
                markers = [str(pn) for pn in fcs.channels]
                df = pd.DataFrame(arr, columns=markers)

                # note filename and class label
                df['sample_id'] = filename
                df['label'] = metadata.loc[metadata['sample_id'] == filename, 'label'].values[0]

                all_data.append(df)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    # Combine all into one big DataFrame
    combined_df = pd.concat(all_data, ignore_index=True)

    # df['Spec_num'] ==

    # Show structure
    print(combined_df.head())
    
    return combined_df


def split(data):
    return train_test_split(data, train_size=0.8)


def main():
    data = download()
    # file = FlowCal.io.FCSData('data/MM.fcs')

    # data = np.array(file)

    # marker_names = [str(pn) for pn in file.channels]

    # df = pd.DataFrame(data, columns=marker_names)

    train, test = split(data)

    yTrain = train['label']
    xTrain = train.drop('label', axis=1)

    yTest = test['label']
    xTest = test.drop('label', axis=1)

    xTrain.to_csv("xTrain.csv", index=False)
    xTest.to_csv("xTest.csv", index=False)

    yTrain.to_csv("yTrain.csv", index=False)
    yTest.to_csv("yTest.csv", index=False)


if __name__ == "__main__":
    main()