import pandas as pd

# Load your food dataset
df = pd.read_csv("diabetic_food_data.csv")  # Replace with your actual filename

# Function to convert each row into a readable text chunk
def row_to_text(row):
    return f"""Food: {row['Food']}
Region: {row['Region']}
Meal: {row['Meal']}
Type: {row['Type']}
Calories: {row['Calories']}
Safe for Diabetic: {row['Safe for Diabetic']}
Glucose Min: {row['Glucose Min']}
Glucose Max: {row['Glucose Max']}"""

# Convert all rows
chunks = [row_to_text(row) for _, row in df.iterrows()]

# Save to a text file (for inspection or debugging)
with open("food_chunks.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk + "\n\n")

print("✅ Text chunks saved to food_chunks.txt")
