import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, accuracy_score, roc_auc_score, 
                           roc_curve, confusion_matrix, precision_recall_curve,
                           f1_score, precision_score, recall_score)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import joblib
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
# ==================== DATA LOADING AND PREPARATION ====================

print("=== MORTGAGE PREDICTION MODEL ===")

# Load data
if os.path.exists('corrected_loan_data.csv'):
    df = pd.read_csv('corrected_loan_data.csv', low_memory=False)
    print("Using corrected dataset from investigation...")
else:
    csv_file_path = r'C:/Users/bindu/Desktop/Final_loan_project/corrected_loan_data.csv'
    df = pd.read_csv(csv_file_path, low_memory=False)
    print("Using raw data with manual correction...")
    
    # Create target column
    approved_actions = [1, 2, 6]
    denied_actions = [3]
    
    df['loan_status'] = np.nan
    df.loc[df['action_taken'].isin(approved_actions), 'loan_status'] = 0
    df.loc[df['action_taken'].isin(denied_actions), 'loan_status'] = 1
    df = df.dropna(subset=['loan_status']).copy()
    df['loan_status'] = df['loan_status'].astype(int)

print(f"Data shape: {df.shape}")
print(f"Approval rate: {(df['loan_status']==0).mean():.1%}")

# ==================== FEATURE ENGINEERING ====================

def robust_numeric_clean(series, feature_name):
    """More robust numeric cleaning"""
    print(f"Cleaning {feature_name}...")
    
    # Handle string conversions
    series_str = series.astype(str).str.strip()
    
    # Replace various null representations
    null_values = ['Exempt', 'NA', 'Not applicable', '', 'nan', 'NaN', 'NULL', 'null']
    for null_val in null_values:
        series_str = series_str.replace(null_val, np.nan)
    
    # Convert to numeric
    numeric_series = pd.to_numeric(series_str, errors='coerce')
    
    print(f"  Valid numeric values: {numeric_series.notna().sum():,} / {len(numeric_series):,}")
    return numeric_series

def comprehensive_dti_conversion(dti_value):
    """Convert DTI values to numeric"""
    if pd.isna(dti_value):
        return np.nan
    
    dti_str = str(dti_value).strip()
    
    if dti_str in ['Exempt', 'NA', 'Not applicable', '', 'nan', 'NaN', 'NULL']:
        return np.nan
    
    try:
        val = float(dti_str)
        return val if 0 <= val <= 100 else np.nan
    except:
        pass
    
    dti_mapping = {
        '<20%': 15, '<20': 15, 'Under 20%': 15,
        '20%-<30%': 25, '20-<30': 25, '20%-30%': 25, '20-30%': 25,
        '30%-<36%': 33, '30-<36': 33, '30%-36%': 33, '30-36%': 33,
        '36%-<50%': 43, '36-<50': 43, '36%-50%': 43, '36-50%': 43,
        '50%-60%': 55, '50-60': 55, '50%-60%': 55,
        '>60%': 70, '>60': 70, 'Over 60%': 70, 'Above 60%': 70
    }
    
    return dti_mapping.get(dti_str, np.nan)

print(f"\n=== ROBUST FEATURE ENGINEERING ===")
feature_cols = ['loan_amount', 'income', 'property_value', 'debt_to_income_ratio', 
               'loan_to_value_ratio', 'loan_term']

# Clean features
df['loan_amount'] = robust_numeric_clean(df['loan_amount'], 'loan_amount')
df['income'] = robust_numeric_clean(df['income'], 'income') 
df['property_value'] = robust_numeric_clean(df['property_value'], 'property_value')
df['debt_to_income_ratio'] = df['debt_to_income_ratio'].apply(comprehensive_dti_conversion)
df['loan_to_value_ratio'] = np.where(
    (df['loan_amount'].notna()) & (df['property_value'].notna()) & (df['property_value'] > 0),
    (df['loan_amount'] / df['property_value']) * 100,
    np.nan
)
df['loan_term'] = robust_numeric_clean(df['loan_term'], 'loan_term')

# Apply reasonable bounds
print("Applying reasonable bounds...")
df['loan_amount'] = df['loan_amount'].where((df['loan_amount'] >= 10000) & (df['loan_amount'] <= 5000000))
df['income'] = df['income'].where((df['income'] >= 10) & (df['income'] <= 1000))
df['property_value'] = df['property_value'].where((df['property_value'] >= 50000) & (df['property_value'] <= 10000000))
df['debt_to_income_ratio'] = df['debt_to_income_ratio'].where((df['debt_to_income_ratio'] >= 0) & (df['debt_to_income_ratio'] <= 100))
df['loan_to_value_ratio'] = df['loan_to_value_ratio'].where((df['loan_to_value_ratio'] >= 1) & (df['loan_to_value_ratio'] <= 150))
df['loan_term'] = df['loan_term'].where((df['loan_term'] >= 60) & (df['loan_term'] <= 480))

# ==================== MODELING DATASET CREATION ====================

model_df = df[['loan_status'] + feature_cols].copy()

# Require at least 4 out of 6 features
completeness_mask = model_df[feature_cols].notna().sum(axis=1) >= 4
model_df = model_df[completeness_mask].copy()

# Conservative imputation
print("\nPerforming conservative imputation...")
for col in feature_cols:
    if model_df[col].isna().any():
        print(f"Imputing {col}...")
        overall_median = model_df[col].median()
        
        if col == 'debt_to_income_ratio':
            fill_val = 35
        elif col == 'loan_to_value_ratio':
            fill_val = 80
        elif col == 'loan_term':
            fill_val = 360
        else:
            fill_val = overall_median if pd.notna(overall_median) else 0
        
        model_df[col] = model_df[col].fillna(fill_val)

print(f"\nFinal modeling dataset: {model_df.shape}")
print(f"Final approval rate: {(model_df['loan_status']==0).mean():.1%}")

# ==================== EVALUATION FUNCTIONS ====================

def plot_roc_curve(y_test, y_pred_proba, model_name="Model"):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
    auc = roc_auc_score(y_test, y_pred_proba[:, 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    plt.show()
    return auc

def plot_precision_recall_curve(y_test, y_pred_proba, model_name="Model"):
    """Plot Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'{model_name}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig('precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_test, y_pred, model_name="Model"):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Approved', 'Denied'],
                yticklabels=['Approved', 'Denied'])
    plt.title(f'{model_name} - Confusion Matrix')  # <--- Updated line
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')  # Optional: save file with model name
    plt.show()
    return cm

def comprehensive_evaluation(model, X_test, y_test, model_name="Model"):
    """Comprehensive model evaluation"""
    print(f"\n=== COMPREHENSIVE EVALUATION: {model_name} ===")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    
    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # AUC calculation if probabilities available
    #if y_pred_proba is not None:
     #   auc = roc_auc_score(y_test, y_pred_proba[:, 1])
      #  print(f"AUC-ROC: {auc:.4f}")
    #else:
     #   auc = None
    if y_pred_proba is not None:
        auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        print(f"{model_name} AUC-ROC: {auc:.4f}")  # Added model_name here
    else:
        auc = None
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='roc_auc') if auc else cross_val_score(model, X_test, y_test, cv=5, scoring='accuracy')
    print(f"CV Scores: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Approved', 'Denied']))
    
    # Plot visualizations if probabilities available
    if y_pred_proba is not None:
        auc_score = plot_roc_curve(y_test, y_pred_proba, model_name)
        plot_precision_recall_curve(y_test, y_pred_proba, model_name)
    cm = plot_confusion_matrix(y_test, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc,
        'cv_scores': cv_scores,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

# ==================== SHAP ANALYSIS FUNCTION ====================

def implement_shap_analysis(model, X_test, feature_cols):
    """Perform SHAP analysis for model interpretability"""
    try:
        print("\nPerforming SHAP analysis...")
        
        # Ensure X_test is properly formatted
        if not isinstance(X_test, pd.DataFrame):
            X_test_df = pd.DataFrame(X_test, columns=feature_cols)
        else:
            X_test_df = X_test[feature_cols].copy()
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        
        # Calculate SHAP values - handle both DataFrame and array inputs
        if hasattr(X_test_df, 'values'):
            shap_values = explainer.shap_values(X_test_df.values)
        else:
            shap_values = explainer.shap_values(X_test_df)
        
        # For binary classification, we want the SHAP values for class 1
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Verify shapes match
        if shap_values.shape[0] != X_test_df.shape[0]:
            raise ValueError(f"Shape mismatch: SHAP values {shap_values.shape} vs X_test {X_test_df.shape}")
        
        # Summary plot
        plt.figure()
        shap.summary_plot(shap_values, X_test_df, feature_names=feature_cols, show=False)
        plt.title('SHAP Summary Plot')
        plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature importance
        shap_importance = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': shap_importance
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features (SHAP values):")
        for idx, row in importance_df.head(10).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        importance_df.head(10).sort_values('importance').plot.barh(
            x='feature', y='importance', legend=False)
        plt.title('Random Forest Feature Importance (SHAP values)')
        plt.xlabel('Mean |SHAP value|')
        plt.ylabel('Feature')
        plt.savefig('rf_shap_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'feature_importance': importance_df,
            'shap_values': shap_values,
            'explainer': explainer
        }
        
    except Exception as e:
        print(f"SHAP plot {str(e)}")
        return {}

# ==================== MODEL COMPARISON ====================

def compare_models(X_train, y_train, X_test, y_test, feature_cols):
    """Compare Random Forest and Logistic Regression models"""
    print("\n=== MODEL COMPARISON ===")
    
    # Models to compare
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=6,
            min_samples_split=50,
            min_samples_leaf=20,
            max_features='sqrt',
            bootstrap=True,
            max_samples=0.8
        ),
        "Logistic Regression": Pipeline([
            ('scaler', StandardScaler()),
            ('logreg', LogisticRegression(
                random_state=42,
                max_iter=1000,
                class_weight='balanced',
                solver='lbfgs'
            ))
        ])
    }
    
    comparison_results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Apply SMOTE only to training data
        
        
        smote = SMOTE(random_state=42, k_neighbors=3)  # Fixed parameter name and removed incorrect method call
        X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)  # Separate the fit_resample call

        # Train and evaluate
        model.fit(X_train_bal, y_train_bal)
        eval_results = comprehensive_evaluation(model, X_test, y_test, name)
        
        # Add model interpretation
        if name == "Logistic Regression":
            try:
                # Get the coefficients
                if hasattr(model, 'named_steps'):  # Pipeline
                    coef = model.named_steps['logreg'].coef_[0]
                else:  # Direct model
                    coef = model.coef_[0]
                
                # Create importance dataframe
                importance_df = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': np.abs(coef)
                }).sort_values('importance', ascending=False)
                
                print("\nTop 10 Most Important Features (Logistic Regression):")
                for idx, row in importance_df.head(10).iterrows():
                    print(f"  {row['feature']}: {row['importance']:.4f}")
                
                # Plot feature importance
                plt.figure(figsize=(10, 6))
                importance_df.head(10).sort_values('importance').plot.barh(
                    x='feature', y='importance', legend=False)
                plt.title('Logistic Regression Feature Importance (Absolute Coefficients)')
                plt.xlabel('Coefficient Magnitude')
                plt.ylabel('Feature')
                plt.savefig('logreg_feature_importance.png', dpi=300, bbox_inches='tight')
                plt.show()
                
                shap_results = {
                    'feature_importance': importance_df,
                    'coefficients': dict(zip(feature_cols, coef))
                }
                
            except Exception as e:
                print(f"Logistic Regression interpretation failed: {e}")
                shap_results = {}
        else:
            # Only perform SHAP on a sample if dataset is large
            if X_test.shape[0] > 1000:
                print("Large dataset detected, using sample for SHAP analysis...")
                sample_idx = np.random.choice(X_test.shape[0], 1000, replace=False)
                X_test_sample = X_test.iloc[sample_idx] if hasattr(X_test, 'iloc') else X_test[sample_idx]
                shap_results = implement_shap_analysis(model, X_test_sample, feature_cols)
            else:
                shap_results = implement_shap_analysis(model, X_test, feature_cols)
        
        comparison_results[name] = {
            'evaluation': eval_results,
            'shap_results': shap_results,
            'model': model
        }
    
    return comparison_results

# ==================== MAIN TRAINING PIPELINE ====================

print(f"\n=== TRAINING PIPELINE ===")
X = model_df[feature_cols]
y = model_df['loan_status']

print(f"Training data shape: {X.shape}")
print(f"Class distribution: {y.value_counts().to_dict()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Compare models
comparison_results = compare_models(X_train, y_train, X_test, y_test, feature_cols)

# Select the best model based on AUC or accuracy
best_model_name = max(comparison_results.keys(), 
                     key=lambda x: comparison_results[x]['evaluation']['auc_roc'] if comparison_results[x]['evaluation']['auc_roc'] is not None 
                     else comparison_results[x]['evaluation']['accuracy'])
best_model = comparison_results[best_model_name]['model']

print(f"\nBest model selected: {best_model_name}")

# ==================== MODEL SAVING ====================

print(f"\n=== SAVING ENHANCED MODELS ===")

model_data = {
    'best_model_name': best_model_name,
    'models': comparison_results,
    'columns': feature_cols,
    'training_info': {
        'total_samples': len(model_df),
        'approval_rate': (model_df['loan_status']==0).mean(),
        'test_accuracy': comparison_results[best_model_name]['evaluation']['accuracy'],
        'test_auc': comparison_results[best_model_name]['evaluation']['auc_roc'],
        'cv_scores_mean': comparison_results[best_model_name]['evaluation']['cv_scores'].mean(),
        'cv_scores_std': comparison_results[best_model_name]['evaluation']['cv_scores'].std()
    },
    'evaluation_results': comparison_results[best_model_name]['evaluation'],
    'shap_results': comparison_results[best_model_name]['shap_results'],
}

joblib.dump(model_data, 'enhanced_model_data.joblib')
print("Models with all components saved!")
