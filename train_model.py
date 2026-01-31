#!/usr/bin/env python3
"""
Student Dropout Early Warning System - Model Training Script
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_recall_curve, average_precision_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('default')
sns.set_palette("husl")

def engineer_features(df):
    """Create engineered features for early detection"""
    df_engineered = df.copy()
    
    # Engagement score (combination of all engagement metrics)
    df_engineered['engagement_score'] = (
        df_engineered['raisedhands'] + 
        df_engineered['VisITedResources'] + 
        df_engineered['AnnouncementsView'] + 
        df_engineered['Discussion']
    ) / 4
    
    # Active participation score (hands + discussion)
    df_engineered['active_participation'] = (
        df_engineered['raisedhands'] + df_engineered['Discussion']
    ) / 2
    
    # Resource utilization score (visited resources + announcements)
    df_engineered['resource_utilization'] = (
        df_engineered['VisITedResources'] + df_engineered['AnnouncementsView']
    ) / 2
    
    # Parent involvement score
    df_engineered['parent_involvement'] = (
        (df_engineered['ParentAnsweringSurvey'] == 'Yes').astype(int) +
        (df_engineered['ParentschoolSatisfaction'] == 'Good').astype(int)
    )
    
    # Absence risk (binary)
    df_engineered['absence_risk'] = (df_engineered['StudentAbsenceDays'] == 'Above-7').astype(int)
    
    # Grade level encoding (numerical)
    grade_mapping = {'G-01': 1, 'G-02': 2, 'G-03': 3, 'G-04': 4, 'G-05': 5, 
                    'G-06': 6, 'G-07': 7, 'G-08': 8, 'G-09': 9, 'G-10': 10, 
                    'G-11': 11, 'G-12': 12}
    df_engineered['grade_level'] = df_engineered['GradeID'].map(grade_mapping)
    
    return df_engineered

def prepare_data(df):
    """Prepare data for machine learning"""
    
    # Features to use
    numerical_features = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion',
                         'engagement_score', 'active_participation', 'resource_utilization',
                         'parent_involvement', 'grade_level']
    
    categorical_features = ['gender', 'StageID', 'SectionID', 'Topic', 'Semester', 
                          'Relation', 'ParentAnsweringSurvey', 'ParentschoolSatisfaction',
                          'StudentAbsenceDays']
    
    # Remove features that might cause data leakage or are not useful
    features_to_use = numerical_features + categorical_features
    
    X = df[features_to_use]
    y = df['dropout_risk']
    
    return X, y, numerical_features, categorical_features

def create_preprocessing_pipeline(numerical_features, categorical_features):
    """Create preprocessing pipeline for ML models"""
    
    # Numerical transformer
    numerical_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    # Categorical transformer
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor

def evaluate_models(X_train, X_test, y_train, y_test, preprocessor):
    """Train and evaluate multiple ML models"""
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Create full pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = pipeline.score(X_test, y_test)
        auc = roc_auc_score(y_test, y_pred_proba)
        aps = average_precision_score(y_test, y_pred_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='roc_auc')
        
        results[name] = {
            'pipeline': pipeline,
            'accuracy': accuracy,
            'auc': auc,
            'aps': aps,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"Accuracy: {accuracy:.3f}")
        print(f"AUC: {auc:.3f}")
        print(f"APS: {aps:.3f}")
        print(f"CV AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
    
    return results

def generate_risk_predictions(model_pipeline, df_original):
    """Generate risk predictions and scores for all students"""
    
    # Prepare data with engineered features
    df_engineered = engineer_features(df_original)
    
    # Get features for prediction
    X, _, _, _ = prepare_data(df_engineered)
    
    # Make predictions
    dropout_probabilities = model_pipeline.predict_proba(X)[:, 1]
    dropout_predictions = model_pipeline.predict(X)
    
    # Create risk categories
    risk_scores = dropout_probabilities
    risk_labels = []
    
    for score in risk_scores:
        if score < 0.3:
            risk_labels.append('Low')
        elif score < 0.7:
            risk_labels.append('Medium')
        else:
            risk_labels.append('High')
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'student_id': range(len(df_original)),
        'risk_score': risk_scores,
        'risk_label': risk_labels,
        'predicted_dropout': dropout_predictions
    })
    
    return results_df, model_pipeline

def analyze_feature_importance(model_pipeline, numerical_features, categorical_features):
    """Analyze and visualize feature importance"""
    
    # Get the classifier from the pipeline
    classifier = model_pipeline.named_steps['classifier']
    preprocessor = model_pipeline.named_steps['preprocessor']
    
    # Get feature names after preprocessing
    feature_names = numerical_features.copy()
    
    # Get categorical feature names after one-hot encoding
    categorical_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    categorical_features_encoded = categorical_encoder.get_feature_names_out(categorical_features)
    feature_names.extend(categorical_features_encoded)
    
    # Get feature importance (works for tree-based models)
    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
        
        # Create feature importance dataframe
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\nTop 15 Most Important Features:")
        print(feature_importance_df.head(15))
        
        return feature_importance_df
    else:
        print("Feature importance not available for this model type")
        return None

def main():
    print("=== Student Dropout Early Warning System ===")
    print("Loading and preprocessing data...")
    
    # Load the dataset
    df = pd.read_csv('xAPI-Edu-Data.csv')
    print(f"Dataset shape: {df.shape}")
    
    # Create binary dropout target (L = dropout risk)
    df['dropout_risk'] = (df['Class'] == 'L').astype(int)
    print(f"Dropout risk distribution: {df['dropout_risk'].value_counts().to_dict()}")
    
    # Apply feature engineering
    df_engineered = engineer_features(df)
    print("Feature engineering completed.")
    
    # Prepare data for modeling
    X, y, numerical_features, categorical_features = prepare_data(df_engineered)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(numerical_features, categorical_features)
    
    # Train and evaluate models
    print("\n=== Model Training and Evaluation ===")
    results = evaluate_models(X_train, X_test, y_train, y_test, preprocessor)
    
    # Select best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['auc'])
    best_model = results[best_model_name]
    
    print(f"\n=== Best Model: {best_model_name} ===")
    print(f"Best AUC: {best_model['auc']:.3f}")
    
    # Save the best model
    joblib.dump(best_model['pipeline'], 'dropout_prediction_model.joblib')
    print("Best model saved as 'dropout_prediction_model.joblib'")
    
    # Generate predictions for all students
    print("\n=== Generating Risk Predictions ===")
    predictions_df, final_model = generate_risk_predictions(best_model['pipeline'], df)
    
    print(f"Total students: {len(predictions_df)}")
    print(f"High risk students: {len(predictions_df[predictions_df['risk_label'] == 'High'])}")
    print(f"Medium risk students: {len(predictions_df[predictions_df['risk_label'] == 'Medium'])}")
    print(f"Low risk students: {len(predictions_df[predictions_df['risk_label'] == 'Low'])}")
    
    # Save predictions to CSV
    predictions_df.to_csv('student_predictions.csv', index=False)
    print("Predictions saved to 'student_predictions.csv'")
    
    # Show high-risk students (top 20)
    high_risk_students = predictions_df[predictions_df['risk_label'] == 'High'].sort_values('risk_score', ascending=False).head(20)
    print("\n=== Top 20 High-Risk Students ===")
    print(high_risk_students[['student_id', 'risk_score', 'risk_label', 'predicted_dropout']].to_string())
    
    # Feature importance analysis
    print("\n=== Feature Importance Analysis ===")
    feature_importance_df = analyze_feature_importance(final_model, numerical_features, categorical_features)
    
    if feature_importance_df is not None:
        feature_importance_df.to_csv('feature_importance.csv', index=False)
        print("Feature importance saved to 'feature_importance.csv'")
    
    # Detailed evaluation
    print("\n=== Detailed Model Evaluation ===")
    print("Classification Report:")
    print(classification_report(y_test, best_model['predictions']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, best_model['predictions'])
    print(cm)
    
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn)  # Recall
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity)
    
    print(f"\nKey Metrics:")
    print(f"Sensitivity (Recall): {sensitivity:.3f}")
    print(f"Specificity: {specificity:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"F1-Score: {f1_score:.3f}")
    print(f"AUC: {roc_auc_score(y_test, best_model['probabilities']):.3f}")
    
    print("\n=== Training Complete ===")
    print("Files generated:")
    print("- dropout_prediction_model.joblib (trained model)")
    print("- student_predictions.csv (risk predictions)")
    print("- feature_importance.csv (feature importance)")

if __name__ == "__main__":
    main()
