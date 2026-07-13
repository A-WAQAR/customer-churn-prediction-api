import pandas as pd
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# removing irrelevant feature
df = df.drop("customerID", axis=1)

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

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
y_pred = rf.predict(x_test)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)

# # visualize confusion matrix
# import seaborn as sns
# import matplotlib.pyplot as plt
# sns.heatmap(
#     cm,
#     annot=True,
#     fmt = "d"
# )
# plt.show()

# precision 
precision_score(y_test, y_pred)

# recall
recall_score(y_test, y_pred)

# f1 score
f1_score(y_test, y_pred)

# classification report 
print(classification_report(y_test, y_pred))


import pandas as pd
df = pd.read_csv("")

# removing irrelevant feature
df = df.drop(
    "customerID",
    axis = 1)

# label encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

df = pd.get_dummies(df, drop_first=True)

x = df.drop(df["Churn"], axis=1)
y = df["Churn"]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state = 42)

from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(random_state=42)
rf.fit(x_train, y_train)
rf_pred = rf.predict(x_test)

# accuracy
from sklearn.metrics import accuracy_score
acc = accuracy_score(y_test, rf_pred)

y_pred = rf.predict(x_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)

import seaborn as sns
import matplotlib.pyplot as plt
sns.heatmap(cm, annot = True, fmt = "d")
plt.show()


from sklearn.metrics import precision_score
ps = precision_score(y_test, y_pred)

from sklearn.metrics import recall_score
rs = recall_score(y_test, y_pred)

from sklearn.metrics import f1_score
fs = f1_score(y_test, y_pred)

from sklearn.metrics import classification_report
cr = classification_report(y_test, y_pred)



