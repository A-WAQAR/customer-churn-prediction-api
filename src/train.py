# load dataset
import pandas as pd
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")


df = df[["tenure", "MonthlyCharges", "Churn"]]



# label encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["Churn"] = le.fit_transform(df["Churn"])

# one hot encoding
df = pd.get_dummies(df, drop_first=True)

# feature selection
x = df.drop("Churn", axis=1)
y = df["Churn"]


# train-test-split
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state=42)

# logistic regression
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=1000)
lr.fit(x_train, y_train)
lr_pred = lr.predict(x_test)

# accuracy
from sklearn.metrics import accuracy_score
lr_acc= accuracy_score(
    y_test, 
    lr_pred
)
print(lr_acc)

# decision tree classifier
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(x_train, y_train)
dt_pred = dt.predict(x_test)

# accuracy
from sklearn.metrics import accuracy_score
dt_acc = accuracy_score(
    y_test,
    dt_pred
)
print(dt_acc)

# random forest classifier
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(random_state=42)
rf.fit(x_train, y_train)
rf_pred = rf.predict(x_test)

# accuracy
from sklearn.metrics import accuracy_score
rf_acc = accuracy_score(
    y_test,
    rf_pred
)
print(rf_acc)

# compare models
print("logistic regression:", lr_acc)
print("decision tree classifier:", dt_acc)
print("random forest:", rf_acc)

# best model selection
scores = {
    "logistic regression": lr_acc,
    "decision tree" : dt_acc,
    "random forest": rf_acc 
}
best_model = max(
    scores,
    key=scores.get
)
print(best_model)

# save best model
import joblib
joblib.dump(
    rf,
    "models/Churn_model_pkl"
)

 