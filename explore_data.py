
# Import Pandas library
import pandas as pd

# Load the student dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# Display first five records
print("\nFIRST FIVE STUDENT RECORDS")
print(df.head())

# Display dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Display all column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Display statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())
