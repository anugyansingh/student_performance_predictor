
import pandas as pd

# Step 1: Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

print("Original Dataset Shape:", df.shape)

# Step 2: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Step 4: Remove duplicate records
df = df.drop_duplicates()

# Step 5: Select important features
selected_features = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "Medu",
    "Fedu",
    "goout",
    "health",
    "G3"
]

df = df[selected_features].copy()

# Step 6: Check final dataset
print("\nCleaned Dataset Shape:", df.shape)

print("\nFinal Dataset:")
print(df.head())

# Step 7: Save cleaned dataset
df.to_csv("dataset/cleaned_student_data.csv", index=False)

print("\nCleaned dataset saved successfully!")
