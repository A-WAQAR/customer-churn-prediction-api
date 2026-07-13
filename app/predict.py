
# load dataset
import pandas as pd
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# print(df.dtypes)
# # basic exploration
# print(df.shape)
print(df.head())
# print(df.columns)
# print(df.info())

# # target variable analysis
# print(df["Churn"].value_counts())

# # visualize churn
# import seaborn as sns
# import matplotlib.pyplot as plt
# sns.countplot(x="Churn", data=df)
# plt.show()

# # missing values check
# print(df.isnull().sum())

# # understand features
# print(df.describe())

# # correlation analysis
# print(df.corr(numeric_only=True))

# # heatmap
# import matplotlib.pyplot as plt
# import seaborn as sns
# plt.figure(figsize=(10,6))
# sns.heatmap(
#     df.corr(numeric_only=True),
#     annot=True
# )
# plt.show()

