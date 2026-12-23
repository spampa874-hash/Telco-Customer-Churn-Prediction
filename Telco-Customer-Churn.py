#region 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV,StratifiedKFold,cross_val_predict

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    make_scorer,
    PrecisionRecallDisplay,
    RocCurveDisplay
)

import joblib
#endregion

#region 2. DATA LOADING & CLEANING
df = pd.read_csv("ML.py/Telco-Customer-Churn.csv")
# print(df.head())
# print(df.columns)
# print(df.info())
# print(df.isna().sum())


# print(df['TotalCharges'].unique().value_counts())
# print((df['TotalCharges'].str.strip()=='').sum())  # blank values
# print((df['tenure']==0).sum())  

df['TotalCharges'] = np.where(df['TotalCharges'].str.strip()=='',np.nan,df['TotalCharges'])
df['TotalCharges'] = df['TotalCharges'].astype(float)

# print(df['customerID'].nunique()==df.shape[0])
# print(df[df.duplicated()])
# print(df['customerID'].duplicated().sum())
df.drop('customerID',axis=1,inplace=True)
#endregion

#region 3. EXPLORATORY DATA ANALYSIS
# print(df.describe())
# print((df.select_dtypes(str)).nunique())
# print(df.select_dtypes(include='object').drop(columns=['customerID']).apply(
#     lambda col: col.value_counts()
# ))
# print(df.select_dtypes(include='number').describe())

# fig,ax = plt.subplots(2,2,figsize=(8,5))
# sns.countplot(data=df,x='SeniorCitizen',ax=ax[0,0])
# sns.histplot(data=df,x='tenure',kde=True,ax=ax[0,1],)
# sns.histplot(data=df,x='MonthlyCharges',kde=True,ax=ax[1,0])
# sns.histplot(data=df,x='TotalCharges',kde=True,ax=ax[1,1])
# plt.tight_layout()
# plt.show()

# sns.heatmap(data=df.select_dtypes(include='number').corr(),annot=True)
# plt.tight_layout()
# plt.show()

# fig,ax = plt.subplots(2,2,figsize=(8,6))
# sns.boxplot(data=df,x='Churn',y='TotalCharges',ax=ax[0,0])
# sns.boxplot(data=df,x='Churn',y='MonthlyCharges',ax=ax[0,1])
# sns.boxplot(data=df,x='Churn',y='tenure',ax=ax[1,0])
# sns.countplot(data=df,x='SeniorCitizen',hue='Churn',ax=ax[1,1])
# plt.tight_layout()
# plt.show()

# print(df.groupby('SeniorCitizen')['Churn'].value_counts(normalize=True)*100)

# print((df.groupby('TechSupport')['Churn'].value_counts(normalize=True))*100)
# sns.countplot(data=df,x='TechSupport',hue='Churn')
# plt.show()

# print((df.groupby('OnlineSecurity')['Churn'].value_counts(normalize=True))*100)
# sns.countplot(data=df,x='OnlineSecurity',hue='Churn')
# plt.show()

# print((df.groupby('PaymentMethod')['Churn'].value_counts(normalize=True))*100)
# sns.countplot(data=df,x='PaymentMethod',hue='Churn')
# plt.show()

# print(pd.crosstab(index=df['OnlineSecurity'],columns=df['TechSupport']))

# print(df.groupby(['OnlineSecurity','PaymentMethod','TechSupport']).size())

# print(df[(df['TechSupport']=='No')&
#          (df['OnlineSecurity']=='No')&
#          (df['PaymentMethod']=='Electronic check')]['Churn'].value_counts(normalize=True)*100)

# print(df.groupby('Contract')['Churn'].value_counts(normalize=True)*100)
# print(df.groupby('PaperlessBilling')['Churn'].value_counts(normalize=True)*100)


# print(df.columns)
#endregion

#region 4. TRAIN-TEST SPLIT
x = df.drop('Churn',axis=1)
y = df['Churn']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
#endregion

#region 5. PREPROCESSING
total_charges_pipeline = Pipeline([
    ('Imputation', SimpleImputer(strategy='constant',fill_value=0)),
    ('Scaler' , StandardScaler())
])
numerical_pipeline = Pipeline([
    ('Imputation',SimpleImputer(strategy='median')),
    ('Scaler',StandardScaler())
])
categorical_pipeline = Pipeline([
    ('Imputation',SimpleImputer(strategy='most_frequent')),
    ('Encoder',OneHotEncoder(drop='first',handle_unknown='ignore'))
])
total_charges_feature = ['TotalCharges']
num_features = ['SeniorCitizen','tenure','MonthlyCharges']
cat_features = ['gender','Partner', 'Dependents','PhoneService', 'MultipleLines', 'InternetService',
       'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
       'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
       'PaymentMethod']
preprocessor = ColumnTransformer([
    ('total_charge',total_charges_pipeline,total_charges_feature),
    ('num',numerical_pipeline,num_features),
    ('cat',categorical_pipeline,cat_features)
])
#endregion


#region 6. MODEL TRAINING
models = {
    'Logistic_Regression_Original' : LogisticRegression(),
    'Logistic_Regression_Balanced' : LogisticRegression(class_weight='balanced'),
    'KNN' : KNeighborsClassifier(),
    'Decision_Tree' : DecisionTreeClassifier(random_state=42),
    'Random_Forest' : RandomForestClassifier(random_state=42)
}
pipelines = {}
for name,model in models.items() :
    pipelines[name] = Pipeline([
        ('Preprocessor',preprocessor),
        ('Classifier',model)
    ])
#endregion

#region 7. MODEL FITTING & PREDICTIONS
predictions = {}
probablities = {}
for name,model_pipeline in pipelines.items():
    pipelines[name].fit(x_train,y_train)
    prob = pipelines[name].predict_proba(x_test)[:,1]
    pred = pipelines[name].predict(x_test)
    predictions[name] = pred
    probablities[name] = prob
#endregion

#region 8. MODEL EVALUATION
def model_evaluation(y_test,y_pred,y_prob):
    accuracy = round(accuracy_score(y_test,y_pred),4)
    recall = round(recall_score(y_test,y_pred,pos_label='Yes',zero_division=0),4)
    precision = round(precision_score(y_test,y_pred,pos_label='Yes',zero_division=0),4)
    f1 = round(f1_score(y_test,y_pred,pos_label='Yes',zero_division=0),4)
    Confusion = confusion_matrix(y_test,y_pred)
    roc_auc = round(roc_auc_score(y_test,y_prob),4)
    ap = round(average_precision_score(y_test,y_prob,pos_label='Yes'),4)
    return{
        'Accuracy' : accuracy,
        'Recall' : recall,
        'Precision' : precision,
        'F1_Score' : f1,
        'Confusion_Matrix' : Confusion,
        'ROC-AUC' : roc_auc,
        'AP' : ap
    }
#endregion
# print(y_train.unique())
# print(model_pipeline.classes_)


#region 9. MODEL EVALUATION RESULTS
evaluation_results = {}
for name , model_pipeline in pipelines.items():
    result = model_evaluation(y_test,predictions[name],probablities[name])
    evaluation_results[name] = result
evaluation_results_df = pd.DataFrame(evaluation_results).T
# print(evaluation_results_df)
#endregion


#region 10. CROSS-VALIDATION
f1_scorer = make_scorer(f1_score, pos_label='Yes',zero_division=0)
cross_val = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
cv_results = {}
for name,model_pipeline in pipelines.items():
    cross = cross_val_score(pipelines[name],x_train,y_train,cv=cross_val,scoring=f1_scorer)
    cv_results[name] = {
        'Mean_score' : round(cross.mean(),3),
        'Std_dv' : round(cross.std(),3)
    }
# print(cv_results)
oof_probabilities = {}
for name,model_pipeline in pipelines.items():
    cv_predict = cross_val_predict(
        pipelines[name],
        x_train,
        y_train,
        cv=cross_val,
        method='predict_proba'
    )
    oof_probabilities[name] = cv_predict[:,1]


fig,ax = plt.subplots(1,1,figsize=(8,6))
for name,model_pipeline in pipelines.items():
    PrecisionRecallDisplay.from_predictions(
        y_train,
        oof_probabilities[name],
        pos_label='Yes',
        name=name,
        ax=ax
    )
# plt.show()
# fig,ax = plt.subplots(1,1,figsize=(8,6))
# for name,model_pipeline in pipelines.items():
#     RocCurveDisplay.from_predictions(
#         y_test,
#         probablities[name],
#         pos_label='Yes',
#         name=name,
#         ax=ax)
# plt.show()

# fig,ax = plt.subplots(1,1,figsize=(8,5))
# for name,model_pipeline in pipelines.items():
#     PrecisionRecallDisplay.from_predictions(
#         y_test,
#         probablities[name],
#         pos_label='Yes',
#         name=name,
#         ax=ax
#     )
# plt.show()
# #endregion


#region 11. HYPERPARAMETER TUNING

inner_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
param_grid_lr = {
    'Classifier__C' : [0.001, 0.01, 0.1, 1, 10, 100, 1000]
}
param_grid_knn = {
    'Classifier__n_neighbors' : [3,5,7,9,11,13,15],
}
param_grid_dst = {
    'Classifier__max_depth':[3, 5, 7, 10, None],
    'Classifier__min_samples_split' : [2, 5, 10, 20],
    'Classifier__min_samples_leaf' : [1, 2, 5, 10]
}
param_grid_rf = {
    'Classifier__n_estimators' : [100, 200, 300],
    'Classifier__max_depth' : [5, 10, 15, None],
    'Classifier__min_samples_split' : [2, 5, 10]
}
nested_oof_probabilities = {
    name: np.zeros(len(x_train)) for name in pipelines
}
model_configs = {
    'Logistic_Regression_Original' : param_grid_lr,
    'Logistic_Regression_Balanced' : param_grid_lr,
    'KNN' : param_grid_knn,
    'Decision_Tree' : param_grid_dst,
    'Random_Forest' : param_grid_rf
}

for outer_train_idx,outer_valid_idx in outer_cv.split(x_train,y_train):
    x_outer_train = x_train.iloc[outer_train_idx]
    x_outer_valid = x_train.iloc[outer_valid_idx]
    y_outer_train = y_train.iloc[outer_train_idx]
    y_outer_valid = y_train.iloc[outer_valid_idx]
    for model_name,param_grid in model_configs.items():
        grid_search = GridSearchCV(
            estimator=pipelines[model_name],
            param_grid=param_grid,
            cv=inner_cv,
            scoring=f1_scorer,
            n_jobs=-1
        )
        grid_search.fit(x_outer_train,y_outer_train)
        outer_valid_prob = grid_search.predict_proba(x_outer_valid)[:, 1]
        nested_oof_probabilities[model_name][outer_valid_idx] = outer_valid_prob


#endregion

#region 12. THRESHOLD ANALYSIS
threshold_results = []
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
for model_name,model_prob in nested_oof_probabilities.items():
    for th in thresholds:
       model_pred = np.where(model_prob>=th,"Yes","No")
       results = model_evaluation(
           y_train,
           model_pred,
           model_prob
       )
       results["Model"] = model_name
       results['Threshold'] = th
       threshold_results.append(results)
threshold_results_df = pd.DataFrame(threshold_results)
threshold_results_df = threshold_results_df.sort_values('F1_Score',ascending=False)
# print(threshold_results_df)

#endregion
#region 13. FINAL HYPERPARAMETER TUNING
best_models = {}
best_params = {}
for model_name,param_grid in model_configs.items():
    final_grid_search = GridSearchCV(
        estimator=pipelines[model_name],
        param_grid=param_grid,
        cv=inner_cv,
        scoring=f1_scorer,
        n_jobs=-1
    )
    final_grid_search.fit(x_train, y_train)
    best_models[model_name] = final_grid_search.best_estimator_
    best_params[model_name] = final_grid_search.best_params_
# print(best_params)

#region 14. MODEL COMPARISON
# fig,ax = plt.subplots(1,1,figsize=(8,5))
# for name,model in best_models.items():
#     RocCurveDisplay.from_predictions(
#         y_test,
#         model.predict_proba(x_test)[:,1],
#         pos_label='Yes',
#         name=name,
#         ax=ax
#     )
# plt.show()
# fig,ax = plt.subplots(1,1,figsize=(8,5))
# for name,model in best_models.items():
#     PrecisionRecallDisplay.from_predictions(
#         y_test,
#         model.predict_proba(x_test)[:,1],
#         pos_label='Yes',
#         name=name,
#         ax=ax
#     )
# plt.show()
tuned_results = {}
for name,model in best_models.items():
    tuned = model_evaluation(
        y_test,
        model.predict(x_test),
        model.predict_proba(x_test)[:,1]
    )
    tuned_results[name] = tuned
tuned_results = pd.DataFrame(tuned_results).T

# print(pd.concat([evaluation_results_df,tuned_results],axis=0))
# endregion

#region 15. THRESHOLD-BASED MODEL EVALUATION

# Select the best threshold for each model
best_thresholds = threshold_results_df.loc[
    threshold_results_df.groupby('Model')['F1_Score'].idxmax()
]

# print(best_thresholds[['Model', 'Threshold', 'F1_Score', 'Recall', 'Precision']])
selected_thresholds = dict(
    zip(best_thresholds['Model'], best_thresholds['Threshold'])
)
threshold_test_results = {}
for name, model in best_models.items():
    model_prob = model.predict_proba(x_test)[:, 1]
    model_pred = np.where(
        model_prob >= selected_thresholds[name],
        'Yes',
        'No'
    )
    results = model_evaluation(y_test, model_pred, model_prob)
    results['Threshold'] = selected_thresholds[name]
    threshold_test_results[name] = results
threshold_test_results = pd.DataFrame(threshold_test_results).T
# print(threshold_test_results)

# endregion
#region 16. FEATURE INTERPRETATION

balanced_lr = best_models['Logistic_Regression_Balanced']
coeff_lr = balanced_lr.named_steps['Classifier'].coef_.flatten()
feature_lr = balanced_lr.named_steps['Preprocessor'].get_feature_names_out()

coeff_feat_lr_df = pd.DataFrame({
    'Feature': feature_lr,
    'Coefficient': coeff_lr
})
coeff_feat_lr_df['Absolute_Coefficient'] = coeff_feat_lr_df['Coefficient'].abs()

coeff_feat_lr_df = coeff_feat_lr_df.sort_values(
    'Absolute_Coefficient', ascending=False
)
# print(coeff_feat_lr_df)
best_rf = best_models['Random_Forest']
feature_rf = best_rf.named_steps['Classifier'].feature_importances_
feature_name_rf = best_rf.named_steps['Preprocessor'].get_feature_names_out()

rf_df = pd.DataFrame({
    'Feature': feature_name_rf,
    'Importance': feature_rf
})
rf_df = rf_df.sort_values('Importance', ascending=False)
# print(rf_df)

#endregion


#region 17. FINAL MODEL SELECTION

final_model = best_models['Logistic_Regression_Balanced']
final_threshold = 0.5
final_model_prob = final_model.predict_proba(x_test)[:, 1]
final_model_pred = np.where(
    final_model_prob >= final_threshold,
    'Yes',
    'No'
)
final_model_results = model_evaluation(
    y_test,
    final_model_pred,
    final_model_prob
)
print("Final Model: Tuned Balanced Logistic Regression")
print("Final Model Results:", final_model_results)
print("Final Threshold:", final_threshold)

#endregion

#region 16. MODEL SAVING

final_model.fit(x, y)
model_bundle = {
    'model': final_model,
    'threshold': final_threshold
}
joblib.dump(model_bundle, 'Telco-Customer-ChurnModel.pkl')
loaded_bundle = joblib.load('Telco-Customer-ChurnModel.pkl')

loaded_model = loaded_bundle['model']
loaded_threshold = loaded_bundle['threshold']

loaded_model_prob = loaded_model.predict_proba(x_test)[:, 1]
loaded_model_pred = np.where(
    loaded_model_prob >= loaded_threshold,
    "Yes",
    "No"
)
refitted_prob = final_model.predict_proba(x_test)[:, 1]
refitted_pred = np.where(refitted_prob >= final_threshold, "Yes", "No")

print(np.array_equal(refitted_pred, loaded_model_pred))

#endregion
