import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
# loading the data from csv file to pandas dataframe
car_dataset = pd.read_csv('/content/drive/MyDrive/archive/car data.csv')
# inspecting the first 5 rows of the dataframe
car_dataset.head()
# checking the number of rows and columns
car_dataset.shape
# getting some information about the dataset
car_dataset.info()
# checking the number of missing values
print(car_dataset.isnull().sum())
# checking the distribution of categorical data
print(car_dataset.Fuel_Type.value_counts())
print(car_dataset.Seller_Type.value_counts())
print(car_dataset.Transmission.value_counts())
car_dataset.Car_Name.count()
plt.figure(figsize=(5, 3))

Top_cars = car_dataset["Car_Name"].value_counts().head(5)
Top_cars.plot(kind="bar")

plt.title("Top 5 Most Common Cars")
plt.xlabel("Car Name")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()
plt.figure(figsize=(5, 3))

car_dataset["Transmission"].value_counts().plot(kind="bar")

plt.title("Transmission Distribution")
plt.xlabel("Transmission Type")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.show()
plt.figure(figsize=(5, 3))

car_dataset["Seller_Type"].value_counts().plot(kind="bar")

plt.title("Seller Type Distribution")
plt.xlabel("Seller Type")
plt.ylabel("Number of Cars")
plt.show()
plt.figure(figsize=(5, 3))

plt.hist(car_dataset["Kms_Driven"], bins=20)

plt.title("Kilometers Driven Distribution")
plt.xlabel("Kilometers Driven")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.show()
plt.figure(figsize=(6, 4))
car_dataset["Fuel_Type"].value_counts().plot(kind="bar")

plt.xlabel("Fuel Type")
plt.ylabel("Number of Cars")
plt.title("Number of Cars by Fuel Type")
plt.show()
plt.figure(figsize=(6, 4))
plt.hist(car_dataset["Selling_Price"], bins=10)

plt.xlabel("Price")
plt.ylabel("Number of Cars")
plt.title("Distribution of Car Prices")
plt.show()
car_dataset.boxplot(figsize=(12, 6))

plt.xticks(rotation=45)
plt.title("Boxplot of Car Dataset")
plt.show()
plt.figure(figsize=(6, 4))
plt.scatter(car_dataset["Year"], car_dataset["Selling_Price"])
plt.xlabel("Year")
plt.ylabel("Selling_Price")
plt.title("Year vs Selling_Price ")
plt.show()
plt.figure(figsize=(6, 4))
plt.scatter(car_dataset["Present_Price"], car_dataset["Selling_Price"])
plt.xlabel("Present_Price")
plt.ylabel("Selling_Price")
plt.title("Present_Price vs Selling_Price")
plt.show()
plt.figure(figsize=(6, 4))
corr = car_dataset[["Year", "Present_Price", "Kms_Driven", "Selling_Price"]].corr()
print(corr)
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()
# encoding "Fuel_Type" Column

# encoding "Seller_Type" Column


# encoding "Transmission" Column
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
car_dataset["Fuel_Type"] = le.fit_transform(car_dataset["Fuel_Type"])
car_dataset["Seller_Type"] = le.fit_transform(car_dataset["Seller_Type"])
car_dataset["Transmission"] = le.fit_transform(car_dataset["Transmission"])
car_dataset.head()
X = car_dataset.drop(['Car_Name','Selling_Price'],axis=1)
Y = car_dataset['Selling_Price']
print(Y)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state=2)
# loading the linear regression model
lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train,Y_train)
# prediction on Testing data
y_pred = lin_reg_model.predict(X_test)
# R squared Error
error_score = metrics.r2_score(Y_test, y_pred)
print("R squared Error : ", error_score)
plt.figure(figsize=(6, 4))
plt.scatter(Y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(" Actual Prices vs Predicted Prices")
plt.show()

print("R2 Score:", metrics.r2_score(Y_test, y_pred))
print("MAE:", metrics.mean_absolute_error(Y_test, y_pred))
print("MSE:", metrics.mean_squared_error(Y_test, y_pred))

