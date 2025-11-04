# Matches .fcs files with corresponding Excel data from Epic.
# Entries exclusive to either source are dropped.

import os
import shutil
import pandas as pd

def clean():

    # desc = pd.read_excel('data/marrow_test.xlsx')

    # Dr. Jaye's labels
    desc = pd.read_excel('data/labeled_jaye.xlsx')

    
    # Grouping same spec_num
    # desc = desc.groupby('Spec_num', as_index=False)['Text'].apply(lambda x: ' '.join(x.dropna()))

    directory = './fcs/'
    new_directory = './rename_fcs/'
    if os.path.exists(new_directory):
        shutil.rmtree(new_directory)
    os.makedirs(new_directory)

    filenames = os.listdir(directory)
    ids = []
    for filename in filenames:
        details = filename.split()
        # print(details)
        id = details[0] + "-" + details[1]
        ids.append(id)
        
        old_path = os.path.join(directory, filename)
        new_filename = id + ".fcs"
        new_path = os.path.join(new_directory, new_filename)
        
        if os.path.exists(new_path):
            os.remove(new_path)
        shutil.copy2(old_path, new_path)

    desc = desc[desc['Spec_num'].isin(ids)]

    # Assign new ID without case number
    # desc['id'] = desc.index
    # desc = desc.drop('Spec_num', axis = 1)

    # Keep only relevant columns
    desc = desc.rename(columns={'DJ label': 'label'})
    desc = desc[['Spec_num', 'label', 'Text']]
    
    desc.to_csv("data/text.csv", index=False)


def main():
    clean()


if __name__ == "__main__":
    main()