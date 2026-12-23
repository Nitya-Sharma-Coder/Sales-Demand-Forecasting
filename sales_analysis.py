import numpy as np
import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer 
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.ensemble import GradientBoostingRegressor

sale_train = pd.read_csv("train.csv",low_memory=False)
sale_store = pd.read_csv("store.csv")
# print(sale_train.head(5))
# print(sale_store.head(5))

# print(sale_train.info())
# print(sale_store.info())

# print(sale_train.shape)
# print(sale_store.shape)

# merge 
df = pd.merge(sale_train,sale_store,on="Store",how="left")
# print(df.shape)
# print(df.head(5))
# print(df.duplicated().sum())
# print(df.isnull().sum())

# print(df.iloc[:,-7:].head(5))
# missing = (df.isnull().sum()/len(df))*100
# print(missing)

# print(df[df["Promo2"]==0][["Promo2","Promo2SinceWeek","Promo2SinceYear","PromoInterval"]].sample(10))



df["Date"] = pd.to_datetime(df["Date"])
# # print(df["Date"].dtype)


# cols = [
#     "CompetitionDistance","CompetitionOpenSinceMonth","CompetitionOpenSinceYear"
#     ]
# # print(df[cols].isnull().sum())
# df[df["CompetitionDistance"].isnull()][cols].head(10)

# print(df[df["CompetitionDistance"].notnull() & (
#     df["CompetitionOpenSinceMonth"].isnull() | 
#     df["CompetitionOpenSinceYear"].isnull()
# )][cols])

# print(sale_train["Store"].map(type).value_counts())
# print(sale_train["Store"].unique()[:20])

# print(sale_store.info())

# missing indicator 
df["CompetitionDistance_Missing"] = (df["CompetitionDistance"].isnull().astype(int))
df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median)

df["CompetitionMonth_Missing"] = (df["CompetitionOpenSinceMonth"].isnull().astype(int))
df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(0)

df["CompetitionYear_Missing"] = (df["CompetitionOpenSinceYear"]).isnull().astype(int)
df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(0)


mask = df["Promo2"]==0
df.loc[mask,"Promo2SinceWeek"]=0
df.loc[mask,"Promo2SinceYear"]=0
df.loc[mask,"PromoInterval"]= "No Promo"

# print(df.duplicated().sum())

# Sale distribution
# plt.figure(figsize=(8,5))
# sns.histplot(df["Sales"],bins=50,kde=True)
# plt.title("Sale distribution")
# plt.xlabel("Sale")
# plt.ylabel("Frequency")
# plt.show()

# Daily sale analysis
# day_sale = df.groupby("DayOfWeek")["Sales"].mean()
# plt.figure(figsize=(8,5))
# sns.barplot(x=day_sale.index,y=day_sale.values)
# plt.title("Average sale by days")
# plt.xlabel("Dayes of the week")
# plt.ylabel("Average sales")
# plt.show()
# Sales by store 
# store_sale = df.groupby("Store")["Sales"].mean()
# top_Store = store_sale.sort_values(ascending=False).head(10)
# plt.figure(figsize=(8,5))
# sns.barplot(x=top_Store.index,y=top_Store.values)
# plt.title("Top 10 stires by average daily sales")
# plt.xlabel("Store id")
# plt.ylabel("Average Daily Sales")
# plt.show()

# plt.figure(figsize=(8,4))
# sns.barplot(data=df,x="Promo2",y="Sales")
# plt.title("Promotion vs Sales")
# plt.xlabel("Promotion")
# plt.ylabel("Average Sales")
# plt.show()

df["Month"] = df["Date"].dt.month 
# monthly_sales = df.groupby("Month")["Sales"].mean()
# plt.figure(figsize=(8,4))
# sns.lineplot(x=monthly_sales.index,y=monthly_sales.values,markers="o")
# plt.title("Average monthly sales")
# plt.xlabel("Month")
# plt.ylabel("Average Sales")
# plt.show()

# plt.figure(figsize=(8,4))
# sns.barplot(data=df,x="StateHoliday",y="Sales")
# plt.title(" StateHoliday vs Sales")
# plt.xlabel(" StateHoliday")
# plt.ylabel("Average Sales")
# plt.show()

# plt.figure(figsize=(8,4))
# hoilday_sales = df.groupby("SchoolHoliday")["Sales"].mean()
# sns.barplot(x=hoilday_sales.index,y=hoilday_sales.values)
# plt.title(" SchoolHoliday vs Sales")
# plt.xlabel("SchoolHoliday")
# plt.ylabel("Average Sales")
# plt.show()

# promo_sales = df.groupby("Promo")["Sales"].mean()
# plt.figure(figsize=(8,4))
# sns.barplot(x=promo_sales.index,y=promo_sales.values)
# plt.title("Promotion vs Average sales")
# plt.xlabel("Promotion")
# plt.ylabel("Average Sales")
# plt.show()

# state_holiday_sales = df.groupby("StateHoliday")["Sales"].mean()
# sns.barplot(x=state_holiday_sales.index,y=state_holiday_sales.values)
# plt.title(" StateHoliday vs Sales")
# plt.xlabel("StateHoliday")
# plt.ylabel("Average Sales")
# plt.show()

def get_season(month):
    if month in [12,1,2]:
        return "Winter"
    elif month in [3,4,5]:
        return "Spring"
    elif month in [6,7,8]:
        return "Summer"
    else:
        return "Autumn"
    
# df["Season"] = df["Month"].apply(get_season)  
# seasonal_sales = df.groupby("Season")["Sales"].mean()
# sns.barplot(x=seasonal_sales.index,y=seasonal_sales.values)
# plt.title("Seasonal Sales Trends")
# plt.xlabel("Seasonal")
# plt.ylabel("Average Sales")
# plt.show()

# print(df.info())

# open_sales = df.groupby("Open")["Sales"].mean()
# sns.barplot(x=open_sales.index,y=open_sales.values)
# plt.title("Store opening Status vs sales")
# plt.xlabel("open")
# plt.ylabel("AVG Sals")
# plt.show()

# sns.heatmap(df.select_dtypes(include="number").corr(),annot=True,cmap="coolwarm")
# plt.title("Correlation heatmap")
# plt.show()

df["Year"] = df["Date"].dt.year 
df["Day"] = df["Date"].dt.day 
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
df["IsWeekend"] = df["DayOfWeek"].isin([6,7]).astype(int)

df["CompetitionDistance"] = pd.to_numeric(df["CompetitionDistance"],errors="coerce")

# print(df[["Date","Year","Month","Day","WeekOfYear","DayOfWeek","IsWeekend"]].sample(5))

# print(df.info())

# print(df.select_dtypes(include="object").columns)

# print(df[["StateHoliday","Assortment","StoreType","PromoInterval","CompetitionDistance"]].sample(5))

# print(df["Assortment"].unique())
# print(df["StoreType"].unique())
# print(df["StateHoliday"].unique())
# print(df["PromoInterval"].unique())

# print(df["Date"].min())
# print(df["Date"].max())

df = df.sort_values("Date")
split_date = df["Date"].quantile(0.8)
train_df = df[df["Date"]<=split_date].copy()
valid_df = df[df["Date"]>split_date].copy()

# print("Training",train_df.shape)
# print("Validation",valid_df.shape)
# print(train_df["Date"].min())
# print(train_df["Date"].max())

X_train = train_df.drop(columns=["Sales","Customers","Date"])
Y_train = train_df["Sales"]
X_valid = valid_df.drop(columns=["Sales","Customers","Date"])
Y_valid = valid_df["Sales"]

numerical_col = X_train.select_dtypes(include=["int64","float64"]).columns.tolist()
categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
# print(numerical_col)
# print(categorical_cols)

# print(X_train.isnull().sum())
# print(Y_train.isnull().sum())
# print(X_valid.isnull().sum())
# # print(Y_valid.isnull().sum())

# print(df["CompetitionDistance"].isnull().sum())
# print(X_train["CompetitionDistance"].isnull().sum())
# print(X_valid["CompetitionDistance"].isnull().sum())
# print(df.isnull().sum())

numerical_transformer = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("encoder",OneHotEncoder(handle_unknown="ignore",drop=None))
])

preprocessor = ColumnTransformer(transformers=[
    ("num",numerical_transformer,numerical_col),
    ("cat",categorical_transformer,categorical_cols)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_valid_processed = preprocessor.transform(X_valid)
# print(X_train_processed.shape)
# print(Y_valid_processed.shape)


lr_model = LinearRegression()
lr_model.fit(X_train_processed,Y_train)
# print("Linear Regression Taining Completed")

rf_model= RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
    )
rf_model.fit(X_train_processed,Y_train)
# print("Random Forest Training Completed")

# gb_model = GradientBoostingRegressor(
#     n_estimators=100,
#     learning_rate=0.1,
#     max_depth=3,
#     random_state=42
# )
# gb_model.fit(X_train_processed,Y_train)
# # print("Grandiant model trained")

lr_pred = lr_model.predict(X_valid_processed)
rf_pred = rf_model.predict(X_valid_processed)
# gb_pred = gb_model.predict(X_valid_processed)

lr_mae = mean_absolute_error(Y_valid,lr_pred)
lr_rmse = np.sqrt(mean_squared_error(Y_valid,lr_pred))
lr_r2 = r2_score(Y_valid,lr_pred)

rf_mae = mean_absolute_error(Y_valid,rf_pred)
rf_rmse = np.sqrt(mean_squared_error(Y_valid,rf_pred))
rf_r2 = r2_score(Y_valid,rf_pred)

# gb_mae = mean_absolute_error(Y_valid,gb_pred)
# gb_rmse = np.sqrt(mean_squared_error(Y_valid,gb_pred))
# gb_r2 = r2_score(Y_valid,gb_pred)

# print("Linear Regression")
# print("MAE:", lr_mae)
# print("RMSE",lr_rmse )
# print("r2 :", lr_r2)

# print("Random foreset regressor")
# print("MAE:", rf_mae)
# print("RMSE",rf_rmse )
# print("r2 :", rf_r2)

# print("Gradient Boosting Results")
# print("MAE:", gb_mae)
# print("RMSE",gb_rmse )
# print("r2 :", gb_r2)

# results = pd.DataFrame({
#     "Model" : ["Linear Regression","Random Forest","Gradient Boosting"],
#     "MAE" : [lr_mae,rf_mae,gb_mae],
#     "RMSE" : [lr_rmse,rf_rmse,gb_rmse],
#     "R2 Score" : [lr_r2,rf_r2,gb_r2]
# })
# print(results)

best_model = rf_model
# print("Best Model : Random Forest Regressor")

# feature_importance = pd.Series(
#     rf_model.feature_importances_
# ).sort_values(ascending=False)
# print(feature_importance.head(15))

# feature_importance.head(15).sort_values().plot(kind="barh")
# plt.title("Top 15 importance features")
# plt.xlabel("Importance")
# plt.show()

import os
import joblib
os.makedirs("model",exist_ok=True)
joblib.dump(rf_model,"model/random_forest.pkl")
joblib.dump(preprocessor,"model/preprocessor.pkl")
# print("Model and preprocessor saved successsfully")


# plt.plot(Y_valid.values[:50],label="Actual")
# plt.plot(rf_pred[:50],label="Predicted")
# plt.title("Actual vs Predicted Sales")
# plt.show()

