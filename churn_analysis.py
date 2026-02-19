import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("customer_data.csv")

# Convert categorical values
data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})
data['ContractType'] = data['ContractType'].map({'Monthly': 0, 'Yearly': 1})

# Churn Rate
churn_rate = data['Churn'].mean() * 100
print("Churn Rate:", churn_rate, "%")

# Revenue Loss
lost_revenue = data[data['Churn'] == 1]['MonthlyCharges'].sum()
print("Revenue Lost Due to Churn:", lost_revenue)

# Features & Target
X = data[['MonthlyCharges', 'Tenure', 'ContractType']]
y = data['Churn']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100, "%")

# Visualization
data.groupby('ContractType')['Churn'].mean().plot(kind='bar')
plt.title("Churn by Contract Type (0=Monthly, 1=Yearly)")
plt.show()
