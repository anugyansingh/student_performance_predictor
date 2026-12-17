
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_student_data.csv")

# Set graph style
sns.set_theme(style="whitegrid")

# 1. Distribution of final grades
plt.figure(figsize=(8, 5))

sns.histplot(df["G3"], bins=15, kde=True)

plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")

plt.savefig("grade_distribution.png")
plt.show()


# 2. Study time vs final grades
plt.figure(figsize=(8, 5))

sns.boxplot(x="studytime", y="G3", data=df)

plt.title("Study Time vs Final Grades")
plt.xlabel("Study Time Category")
plt.ylabel("Final Grade")

plt.savefig("studytime_vs_grades.png")
plt.show()


# 3. Previous grades vs final grades
plt.figure(figsize=(8, 5))

sns.scatterplot(x="G2", y="G3", data=df)

plt.title("Second Period Grade vs Final Grade")
plt.xlabel("Second Period Grade")
plt.ylabel("Final Grade")

plt.savefig("previous_vs_final.png")
plt.show()


# 4. Absences vs final grades
plt.figure(figsize=(8, 5))

sns.scatterplot(x="absences", y="G3", data=df)

plt.title("Absences vs Final Grades")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")

plt.savefig("absences_vs_grades.png")
plt.show()


# 5. Correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Performance Correlation Heatmap")

plt.savefig("correlation_heatmap.png")
plt.show()

print("EDA completed successfully!")
