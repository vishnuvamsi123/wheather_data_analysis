import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import os

# Create an output directory for saving results and plots
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

print("--- Step 1: Load the Data ---")
# Load the weather dataset
df = pd.read_csv('weather.csv')
print("Dataset successfully loaded.")

# Step 2: Data Exploration
print("\n--- Step 2: Data Exploration ---")
print("First 5 rows of the dataset:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nDataset Summary Statistics:")
print(df.describe())

# Step 3: Data Visualization
print("\n--- Step 3: Data Visualization (Pairplot) ---")
# Configure styling for our plots
sns.set_theme(style="whitegrid")

# Create a pair plot to visualize relationships between numeric variables
plt.figure(figsize=(8, 6))
# Select key variables to plot
key_vars = ['MinTemp', 'MaxTemp', 'Rainfall']
# Drop rows with null values in these columns to avoid plotting issues
plot_df = df[key_vars].dropna()

pairplot = sns.pairplot(plot_df)
pairplot_path = os.path.join(output_dir, "pairplot.png")
pairplot.savefig(pairplot_path)
plt.close()
print(f"EDA Pairplot saved to {pairplot_path}")

# Step 4: Feature Engineering
print("\n--- Step 4: Feature Engineering ---")
# Since the weather.csv file does not contain a 'Date' column, we generate a Date range
# starting from 2025-01-01 for the length of the dataset (367 days)
df['Date'] = pd.date_range(start='2025-01-01', periods=len(df))
df['Month'] = df['Date'].dt.month
print("Generated 'Date' and 'Month' columns successfully.")

# Step 5: Data Analysis
print("\n--- Step 5: Data Analysis ---")
# Calculate average MaxTemp by month
monthly_avg_max_temp = df.groupby('Month')['MaxTemp'].mean()
print("Monthly Average Max Temperature calculated:")
print(monthly_avg_max_temp)

# Step 6: Data Visualization (Part 2)
print("\n--- Step 6: Data Visualization (Part 2) ---")
plt.figure(figsize=(10, 5))
plt.plot(monthly_avg_max_temp.index, monthly_avg_max_temp.values, marker='o', color='crimson', linewidth=2)
plt.xlabel('Month')
plt.ylabel('Average Max Temperature (°C)')
plt.title('Monthly Average Max Temperature')
plt.xticks(range(1, 13))
plt.grid(True, linestyle='--', alpha=0.7)

monthly_temp_path = os.path.join(output_dir, "monthly_avg_max_temp.png")
plt.savefig(monthly_temp_path)
plt.close()
print(f"Monthly Average Max Temperature plot saved to {monthly_temp_path}")

# Step 7: Advanced Analysis (Rainfall Prediction)
print("\n--- Step 7: Advanced Analysis (Rainfall Prediction) ---")
# Drop rows containing missing values in the features or target column
ml_df = df[['MinTemp', 'MaxTemp', 'Rainfall']].dropna()

# Prepare features (X) and target (y)
X = ml_df[['MinTemp', 'MaxTemp']]
y = ml_df['Rainfall']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
print("Linear Regression model for Rainfall prediction trained successfully!")

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate the Mean Squared Error (MSE)
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error for Rainfall Prediction: {mse:.4f}')

# Step 8: Conclusions and Insights
print("\n--- Step 8: Conclusions and Insights ---")
# Corrected Rainfall aggregation to find actual highest/lowest rainfall months
monthly_avg_rainfall = df.groupby('Month')['Rainfall'].mean()

highest_rainfall_month = monthly_avg_rainfall.idxmax()
lowest_rainfall_month = monthly_avg_rainfall.idxmin()

print(f"Highest average rainfall month: Month {highest_rainfall_month} ({monthly_avg_rainfall[highest_rainfall_month]:.2f} mm)")
print(f"Lowest average rainfall month: Month {lowest_rainfall_month} ({monthly_avg_rainfall[lowest_rainfall_month]:.2f} mm)")

# Also print highest temperature months for additional insight
highest_temp_month = monthly_avg_max_temp.idxmax()
lowest_temp_month = monthly_avg_max_temp.idxmin()
print(f"Highest average temperature month: Month {highest_temp_month} ({monthly_avg_max_temp[highest_temp_month]:.2f} °C)")
print(f"Lowest average temperature month: Month {lowest_temp_month} ({monthly_avg_max_temp[lowest_temp_month]:.2f} °C)")

