import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# DATASET
data = StringIO("""
Temperature,Humidity,PM2.5,PM10,NO2,SO2,CO,Proximity_to_Industrial_Areas,Population_Density,Air Quality
29.8,59.1,5.2,17.9,18.9,9.2,1.72,6.3,319,Moderate
28.3,75.6,2.3,12.2,30.8,9.7,1.64,6,611,Moderate
23.1,74.7,26.7,33.8,24.4,12.6,1.63,5.2,619,Moderate
27.1,39.1,6.1,6.3,13.5,5.3,1.15,11.1,551,Good
26.5,70.7,6.9,16,21.9,5.6,1.01,12.7,303,Good
39.4,96.6,14.6,35.5,42.9,17.9,1.82,3.1,674,Hazardous
41.7,82.5,1.7,15.8,31.1,12.7,1.8,4.6,735,Poor
31,59.6,5,16.8,24.2,13.6,1.38,6.3,443,Moderate
29.4,93.8,10.3,22.7,45.1,11.8,2.03,5.4,486,Poor
33.2,80.5,11.1,24.4,32,15.3,1.69,4.9,535,Poor
""")

# LOAD DATASET
df = pd.read_csv(data)

# REMOVE NULL VALUES
df = df.dropna()

# DISPLAY DATA
print("FIRST 5 ROWS OF DATASET:")
print(df.head())

print("\nDATASET INFORMATION:")
print(df.info())

print("\nNULL VALUES:")
print(df.isnull().sum())

print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# TEMPERATURE VS PM2.5
plt.figure(figsize=(7,4))
plt.scatter(df["Temperature"], df["PM2.5"])
plt.xlabel("Temperature")
plt.ylabel("PM2.5")
plt.title("Temperature vs PM2.5")
plt.show()

# PM2.5 LINE GRAPH
plt.figure(figsize=(7,4))
plt.plot(df["PM2.5"])
plt.xlabel("Index")
plt.ylabel("PM2.5")
plt.title("PM2.5 Line Graph")
plt.show()

# PM2.5 BAR GRAPH
plt.figure(figsize=(7,4))
plt.bar(df.index, df["PM2.5"])
plt.xlabel("Records")
plt.ylabel("PM2.5")
plt.title("PM2.5 Bar Graph")
plt.show()

# HISTOGRAM
plt.figure(figsize=(7,4))
plt.hist(df["PM2.5"], bins=5)
plt.xlabel("PM2.5")
plt.ylabel("Frequency")
plt.title("PM2.5 Histogram")
plt.show()

# HUMIDITY VS PM2.5
plt.figure(figsize=(7,4))
plt.scatter(df["Humidity"], df["PM2.5"])
plt.xlabel("Humidity")
plt.ylabel("PM2.5")
plt.title("Humidity vs PM2.5")
plt.show()

# FEATURE SELECTION
X = df[[
    "Temperature",
    "Humidity",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "Proximity_to_Industrial_Areas",
    "Population_Density"
]]

y = df["PM2.5"]

# POLYNOMIAL FEATURES
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_poly,
    y,
    test_size=0.2,
    random_state=42
)

# MODEL TRAINING
model = LinearRegression()
model.fit(X_train, y_train)

# PREDICTION
y_pred = model.predict(X_test)

# MODEL EVALUATION
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\nMODEL EVALUATION")
print("R2 SCORE :", r2)
print("MSE :", mse)
print("RMSE :", rmse)

# ACTUAL VS PREDICTED GRAPH
plt.figure(figsize=(7,4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.title("Actual vs Predicted PM2.5")
plt.show()

# USER INPUT PREDICTION
print("\nENTER VALUES FOR PREDICTION")

temperature = float(input("Enter Temperature : "))
humidity = float(input("Enter Humidity : "))
pm10 = float(input("Enter PM10 : "))
no2 = float(input("Enter NO2 : "))
so2 = float(input("Enter SO2 : "))
co = float(input("Enter CO : "))
proximity = float(input("Enter Proximity to Industrial Areas : "))
population = float(input("Enter Population Density : "))

# CREATE NEW DATAFRAME
new_data = pd.DataFrame(
    [[temperature, humidity, pm10, no2, so2, co, proximity, population]],
    columns=[
        "Temperature",
        "Humidity",
        "PM10",
        "NO2",
        "SO2",
        "CO",
        "Proximity_to_Industrial_Areas",
        "Population_Density"
    ]
)

# CONVERT TO POLYNOMIAL FEATURES
new_data_poly = poly.transform(new_data)

# PREDICT PM2.5
prediction = model.predict(new_data_poly)
predicted_value = prediction[0]

print("\nPREDICTED PM2.5 VALUE :", predicted_value)

# AIR QUALITY CATEGORY
if predicted_value <= 12:
    print("AIR QUALITY : GOOD")

elif predicted_value <= 35:
    print("AIR QUALITY : MODERATE")

elif predicted_value <= 55:
    print("AIR QUALITY : POOR")

else:
    print("AIR QUALITY : HAZARDOUS")