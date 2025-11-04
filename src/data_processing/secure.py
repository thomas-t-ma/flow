# Creates new IDs based off of text.csv dataframe, then maps it onto the .fcs files.

import os
import pandas as pd
import hashlib
import shutil

# Paths
csv_path = "data/text.csv"
file_folder = "rename_fcs"
output_folder = "secure_fcs"
os.makedirs(output_folder, exist_ok=True)

id_mapping = {}
count = 0

df = pd.read_csv(csv_path)

def obfuscate_id(original_id):
    global count
    count += 1
    return "mm25-" + str(count)


df["New_ID"] = df["Spec_num"].apply(obfuscate_id)

if os.path.exists(output_folder):
    shutil.rmtree(output_folder)  # Deletes the folder and all its contents
    print(f"Folder '{output_folder}' and its contents deleted.")

os.makedirs(output_folder)  # Creates a new, empty folder
print(f"Folder '{output_folder}' created.")

# Rename files and move them
for _, row in df.iterrows():
    original_id = str(row["Spec_num"])
    new_id = row["New_ID"]

    # Find file(s) that match the original ID
    for filename in os.listdir(file_folder):
        if original_id in filename:
            old_path = os.path.join(file_folder, filename)
            new_filename = filename.replace(original_id, new_id)
            new_path = os.path.join(output_folder, new_filename)
            
            # Overwrite if exists
            if os.path.exists(new_path):
                os.remove(new_path)
            
            shutil.copy2(old_path, new_path)  # copy & preserve original
            break  # stop after first match (optional, depending on naming convention)

mapping_df = df[["Spec_num", "New_ID"]]
mapping_df.to_csv("private/id_mapping.csv", index=False)

# Re-order
id = df.pop('New_ID')
df.insert(0, 'id', id)


# Save updated Excel with new IDs
df.drop(columns=["Spec_num"]).to_csv("cleaned_data/text.csv", index=False)
