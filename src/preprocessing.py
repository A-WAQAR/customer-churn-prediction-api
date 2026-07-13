# load dataset
import pandas as pd
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.isnull().sum().sum())



# print(df.head())
# print(df.columns)

# missing values check
print(df.isnull().sum().sum())

# # check data types
# print(df.dtypes)

# # label encoding
# from sklearn.preprocessing import LabelEncoder
# le = LabelEncoder()
# df["gender"] = le.fit_transform(
#     df["gender"]
# )
# print(df["gender"])

# # encode target variable
# df["Churn"] = le.fit_transform(
#     df["Churn"]
# )
# print(df["Churn"])

# # one-hot-encoding
# dl = pd.get_dummies(
#     df,
#     columns=["InternetService"]
# )
# print(dl)

# # feature selection
# x = df.drop(
#     "Churn",
#     axis=1
# )
# y = df["Churn"]
# print(x)
# print(y)

# # train-test-split
# from sklearn.model_selection import train_test_split
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# # verify shape
# print(x_train.shape)
# print(x_test.shape)


