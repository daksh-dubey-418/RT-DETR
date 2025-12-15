# import pandas as pd 
# import os 

# a=pd.read_csv(r"C:\Users\devel\Downloads\_SELECT_Dataset_Version_Frame_Mapping_columns_dvm_id_AS_mapping__202512111910.csv")

# image_name=[]
# video_name=a['video_name']
# frame_name=a['image_id']

# for i in range(len(video_name)):
#     r=""
#     r+=video_name + "_" + frame_name
#     image_name.append(r)
# print(len(image_name))

# c=[os.listdir(r"C:\Users\devel\Desktop\Polpy\my_project\client_data\negative_samples")]
# # d=os.listdir(r"C:\Users\devel\Desktop\Polpy\my_project\classification_dataset\negative_samples")
# # print(len(c))
# # for i in d:
# #     c.append(i)
# print(len(c),c)
# l=[]
# d=[]
# # for i in c:
# #     d.append(str(i))
# for i in range(len(image_name)):
#     k=image_name[i]
#     o=0
#     for j in range(len(c)):
#         if j==k:
#             o+=1
#             break
#     if o==0:
#         l.append(k)
# print(l)
# import pandas as pd 
# import os 

# # 1. Read the CSV
# csv_path = r"C:\Users\devel\Downloads\_SELECT_Dataset_Version_Frame_Mapping_columns_dvm_id_AS_mapping__202512111910.csv"
# a = pd.read_csv(csv_path)

# # 2. Create the image names using Pandas (Vectorized - Instant)
# # We ensure values are strings using .astype(str) just in case
# a['generated_name'] = a['video_name'].astype(str) + "_" + a['image_id'].astype(str)
# target_images = a['generated_name'].tolist()

# print(f"Total images in CSV: {len(target_images)}")

# # 3. Get files from directory (Remove the extra brackets [])
# folder_path = r"C:\Users\devel\Desktop\Polpy\my_project\client_data\negative_samples"
# folder_files = os.listdir(folder_path)

# # Convert to a set for instant searching
# folder_files_set = set(folder_files)
# w=[]
# for i in folder_files_set:
#     r=i[:len(i)-5]
#     w.append(r)
# print(f"Total images in Folder: {len(folder_files)}")

# # 4. Find images present in CSV but MISSING from Folder
# missing_files = []

# for img in target_images:
#     # We check if the image is NOT in the folder set
#     if img not in w:
#         missing_files.append(img)

# print(f"Number of missing files: {len(missing_files)}")
# # print(missing_files)










import pandas as pd 
import os 

# 1. Read CSV
csv_path = r"C:\Users\devel\Downloads\_SELECT_Dataset_Version_Frame_Mapping_columns_dvm_id_AS_mapping__202512111910.csv"
a = pd.read_csv(csv_path)

# 2. GENERATE NAMES (FIXED: Added ".png")
# We combine Video Name + "_" + Image ID + ".png"
a['generated_name'] = a['video_name'].astype(str) + "_" + a['image_id'].astype(str) + ".png"
target_images = a['generated_name'].tolist()

print(f"Total images expected from CSV: {len(target_images)}")

# 3. Read Folder
folder_path = r"C:\Users\devel\Desktop\Polpy\my_project\client_data\negative_samples"
folder_files = os.listdir(folder_path)
folder_files_set = set(folder_files) # Convert to set for fast checking

print(f"Total images found in Folder: {len(folder_files)}")

# 4. Find Missing
missing_files = []
for img in target_images:
    if img not in folder_files_set:
        missing_files.append(img)

print(f"Number of missing files: {len(missing_files)}")

# Optional: Print first 5 missing to verify
# if len(missing_files) > 0:
#     print("Example missing files:", missing_files[:5])
print(missing_files)