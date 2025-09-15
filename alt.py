# Assignment: Analyzing Data with Pandas and Visualizing Results with Matplotlib

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset

try:
    # Load Iris dataset from sklearn and convert to DataFrame
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head())
    
    # Check data types and missing values
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isnull().sum())
    
    # Since no missing values, no cleaning needed
except Exception as e:
    print(f"Error loading or exploring dataset: {e}")

# Task 2: Basic Data Analysis

try:
    # Basic statistics of numerical columns
    print("\nBasic statistics:")
    print(df.describe())
    
    # Group by species and compute mean of numerical columns
    species_group = df.groupby('species').mean()
    print("\nMean values grouped by species:")
    print(species_group)
    
    # Observations:
    # - Setosa species has smaller sepal and petal sizes compared to others.
    # - Versicolor and Virginica have larger and similar measurements.
except Exception as e:
    print(f"Error during data analysis: {e}")

# Task 3: Data Visualization

try:
    sns.set(style="whitegrid")
    
    # 1. Line chart: Since no time-series, plot mean sepal length per species as a line chart
    plt.figure(figsize=(8,5))
    species_group['sepal length (cm)'].plot(kind='line', marker='o')
    plt.title('Mean Sepal Length per Species (Line Chart)')
    plt.xlabel('Species')
    plt.ylabel('Mean Sepal Length (cm)')
    plt.xticks(ticks=range(len(species_group.index)), labels=species_group.index)
    plt.grid(True)
    plt.show()
    
    # 2. Bar chart: Average petal length per species
    plt.figure(figsize=(8,5))
    sns.barplot(x='species', y='petal length (cm)', data=df, ci=None)
    plt.title('Average Petal Length per Species (Bar Chart)')
    plt.xlabel('Species')
    plt.ylabel('Petal Length (cm)')
    plt.show()
    
    # 3. Histogram: Distribution of sepal width
    plt.figure(figsize=(8,5))
    plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
    plt.title('Distribution of Sepal Width (Histogram)')
    plt.xlabel('Sepal Width (cm)')
    plt.ylabel('Frequency')
    plt.show()
    
    # 4. Scatter plot: Sepal length vs Petal length colored by species
    plt.figure(figsize=(8,5))
    sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='Set1')
    plt.title('Sepal Length vs Petal Length (Scatter Plot)')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend(title='Species')
    plt.show()
    
except Exception as e:
    print(f"Error during visualization: {e}")

# Summary of findings:
# - Setosa species has distinctly smaller petal and sepal sizes.
# - Sepal width distribution is roughly normal with some variation.
# - Positive correlation between sepal length and petal length, varying by species.
# Assignment: Analyzing Data with Pandas and Visualizing Results with Matplotlib