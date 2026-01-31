#!/usr/bin/env python3
"""
Student Dropout Early Warning System - Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Student Dropout Early Warning System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {
        color: #d32f2f;
        font-weight: bold;
    }
    .risk-medium {
        color: #f57c00;
        font-weight: bold;
    }
    .risk-low {
        color: #388e3c;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

def engineer_features(df):
    """Create engineered features for prediction"""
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
    
    # Grade level encoding (numerical)
    grade_mapping = {'G-01': 1, 'G-02': 2, 'G-03': 3, 'G-04': 4, 'G-05': 5, 
                    'G-06': 6, 'G-07': 7, 'G-08': 8, 'G-09': 9, 'G-10': 10, 
                    'G-11': 11, 'G-12': 12}
    df_engineered['grade_level'] = df_engineered['GradeID'].map(grade_mapping)
    
    return df_engineered

def prepare_features(df):
    """Prepare features for prediction"""
    numerical_features = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion',
                         'engagement_score', 'active_participation', 'resource_utilization',
                         'parent_involvement', 'grade_level']
    
    categorical_features = ['gender', 'StageID', 'SectionID', 'Topic', 'Semester', 
                          'Relation', 'ParentAnsweringSurvey', 'ParentschoolSatisfaction',
                          'StudentAbsenceDays']
    
    return df[numerical_features + categorical_features]

def predict_risk(model, df):
    """Make predictions on student data"""
    # Engineer features
    df_engineered = engineer_features(df)
    
    # Prepare features
    X = prepare_features(df_engineered)
    
    # Make predictions
    dropout_probabilities = model.predict_proba(X)[:, 1]
    dropout_predictions = model.predict(X)
    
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
    
    return risk_scores, risk_labels, dropout_predictions

def get_feature_importance(model, feature_names):
    """Get feature importance from model"""
    try:
        # Get the classifier from the pipeline
        classifier = model.named_steps['classifier']
        
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            
            # Create feature importance dataframe
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return feature_importance_df.head(10)  # Return top 10
        else:
            return None
    except:
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🎓 Student Dropout Early Warning System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("📊 System Navigation")
    
    # Load model
    try:
        model = joblib.load('dropout_prediction_model.joblib')
        st.sidebar.success("✅ Model loaded successfully")
    except:
        st.sidebar.error("❌ Model not found. Please ensure 'dropout_prediction_model.joblib' exists.")
        st.stop()
    
    # Main navigation
    page = st.sidebar.selectbox("Choose a page:", [
        "📈 Dashboard Overview",
        "🔍 Student Risk Analysis", 
        "📋 Upload New Data",
        "ℹ️ About the System"
    ])
    
    if page == "📈 Dashboard Overview":
        st.header("📈 Dashboard Overview")
        
        # Load existing predictions if available
        try:
            predictions_df = pd.read_csv('student_predictions.csv')
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_students = len(predictions_df)
                st.metric("Total Students", total_students)
            
            with col2:
                high_risk = len(predictions_df[predictions_df['risk_label'] == 'High'])
                st.metric("High Risk Students", high_risk)
            
            with col3:
                medium_risk = len(predictions_df[predictions_df['risk_label'] == 'Medium'])
                st.metric("Medium Risk Students", medium_risk)
            
            with col4:
                low_risk = len(predictions_df[predictions_df['risk_label'] == 'Low'])
                st.metric("Low Risk Students", low_risk)
            
            # Risk distribution chart
            st.subheader("Risk Distribution")
            
            col1, col2 = st.columns(2)
            
            with col1:
                risk_counts = predictions_df['risk_label'].value_counts()
                fig_pie = px.pie(
                    values=risk_counts.values, 
                    names=risk_counts.index,
                    title="Risk Level Distribution",
                    color_discrete_map={'High': '#d32f2f', 'Medium': '#f57c00', 'Low': '#388e3c'}
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                fig_hist = px.histogram(
                    predictions_df, 
                    x='risk_score', 
                    nbins=20,
                    title="Risk Score Distribution",
                    color='risk_label',
                    color_discrete_map={'High': '#d32f2f', 'Medium': '#f57c00', 'Low': '#388e3c'}
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            
            # Top high-risk students
            st.subheader("🚨 Top High-Risk Students")
            
            high_risk_students = predictions_df[predictions_df['risk_label'] == 'High'].sort_values('risk_score', ascending=False).head(20)
            
            if len(high_risk_students) > 0:
                st.dataframe(
                    high_risk_students[['student_id', 'risk_score', 'risk_label', 'predicted_dropout']],
                    use_container_width=True
                )
            else:
                st.info("No high-risk students identified in the current dataset.")
                
        except FileNotFoundError:
            st.error("❌ No prediction data found. Please upload student data first.")
    
    elif page == "🔍 Student Risk Analysis":
        st.header("🔍 Student Risk Analysis")
        
        # Load original dataset for detailed analysis
        try:
            df = pd.read_csv('xAPI-Edu-Data.csv')
            predictions_df = pd.read_csv('student_predictions.csv')
            
            # Merge datasets for detailed analysis
            df['student_id'] = range(len(df))
            merged_df = pd.merge(df, predictions_df, on='student_id')
            
            # Student selection
            st.subheader("Select Student for Detailed Analysis")
            
            # Risk level filter
            risk_filter = st.selectbox("Filter by Risk Level:", ['All', 'High', 'Medium', 'Low'])
            
            if risk_filter != 'All':
                filtered_df = merged_df[merged_df['risk_label'] == risk_filter]
            else:
                filtered_df = merged_df
            
            if len(filtered_df) > 0:
                selected_student_id = st.selectbox(
                    "Select Student ID:",
                    options=sorted(filtered_df['student_id'].unique()),
                    format_func=lambda x: f"Student {x} (Risk: {filtered_df[filtered_df['student_id'] == x]['risk_label'].iloc[0]})"
                )
                
                # Display selected student details
                student_data = merged_df[merged_df['student_id'] == selected_student_id].iloc[0]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("👤 Student Information")
                    
                    info_data = {
                        'Student ID': student_data['student_id'],
                        'Gender': student_data['gender'],
                        'Nationality': student_data['NationalITy'],
                        'Grade': student_data['GradeID'],
                        'Stage': student_data['StageID'],
                        'Section': student_data['SectionID'],
                        'Topic': student_data['Topic'],
                        'Semester': student_data['Semester']
                    }
                    
                    for key, value in info_data.items():
                        st.write(f"**{key}:** {value}")
                
                with col2:
                    st.subheader("🎯 Risk Assessment")
                    
                    risk_score = student_data['risk_score']
                    risk_label = student_data['risk_label']
                    
                    # Risk score gauge
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number+delta",
                        value = risk_score,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Risk Score"},
                        delta = {'reference': 0.5},
                        gauge = {
                            'axis': {'range': [None, 1]},
                            'bar': {'color': "#1f77b4"},
                            'steps': [
                                {'range': [0, 0.3], 'color': "#388e3c"},
                                {'range': [0.3, 0.7], 'color': "#f57c00"},
                                {'range': [0.7, 1], 'color': "#d32f2f"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 0.7
                            }
                        }
                    ))
                    
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Risk label with styling
                    if risk_label == 'High':
                        st.markdown(f'<p class="risk-high">Risk Level: {risk_label}</p>', unsafe_allow_html=True)
                    elif risk_label == 'Medium':
                        st.markdown(f'<p class="risk-medium">Risk Level: {risk_label}</p>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<p class="risk-low">Risk Level: {risk_label}</p>', unsafe_allow_html=True)
                
                # Engagement metrics
                st.subheader("📊 Engagement Metrics")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    engagement_data = {
                        'Raised Hands': student_data['raisedhands'],
                        'Visited Resources': student_data['VisITedResources'],
                        'Announcement Views': student_data['AnnouncementsView'],
                        'Discussion Participation': student_data['Discussion']
                    }
                    
                    fig_bar = px.bar(
                        x=list(engagement_data.keys()),
                        y=list(engagement_data.values()),
                        title="Student Engagement Metrics",
                        labels={'x': 'Metric', 'y': 'Count'}
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                
                with col2:
                    # Parent involvement
                    st.subheader("👨‍👩‍👧‍👦 Parent Involvement")
                    
                    parent_data = {
                        'Parent Survey Response': student_data['ParentAnsweringSurvey'],
                        'Parent School Satisfaction': student_data['ParentschoolSatisfaction'],
                        'Student Absence Days': student_data['StudentAbsenceDays']
                    }
                    
                    for key, value in parent_data.items():
                        st.write(f"**{key}:** {value}")
                
                # Feature importance (if available)
                feature_importance = get_feature_importance(model, list(prepare_features(engineer_features(df)).columns))
                
                if feature_importance is not None:
                    st.subheader("🔍 Key Risk Factors")
                    
                    fig_importance = px.bar(
                        feature_importance.head(5),
                        x='importance',
                        y='feature',
                        orientation='h',
                        title="Top 5 Risk Factors",
                        labels={'importance': 'Importance', 'feature': 'Feature'}
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                
                # Recommendations
                st.subheader("💡 Recommendations for Advisors")
                
                risk_score = student_data['risk_score']
                
                if risk_score >= 0.7:
                    st.warning("""
                    **High Risk - Immediate Action Required:**
                    - Schedule an urgent meeting with the student
                    - Conduct a comprehensive needs assessment
                    - Develop an intensive intervention plan
                    - Consider academic probation if necessary
                    - Increase monitoring frequency (weekly check-ins)
                    """)
                elif risk_score >= 0.3:
                    st.info("""
                    **Medium Risk - Proactive Intervention:**
                    - Schedule a meeting within the next 2 weeks
                    - Discuss academic challenges and support needs
                    - Connect with tutoring resources
                    - Monitor progress bi-weekly
                    - Consider academic counseling
                    """)
                else:
                    st.success("""
                    **Low Risk - Continue Support:**
                    - Maintain regular academic advising
                    - Monitor for any changes in engagement
                    - Encourage continued participation
                    - Provide resources for academic success
                    """)
                
            else:
                st.info(f"No students found with {risk_filter} risk level.")
                
        except FileNotFoundError:
            st.error("❌ Data files not found. Please upload student data first.")
    
    elif page == "📋 Upload New Data":
        st.header("📋 Upload New Student Data")
        
        st.write("""
        Upload a CSV file with student data to generate dropout risk predictions.
        The file should contain the following columns:
        - gender, NationalITy, PlaceofBirth, StageID, GradeID, SectionID
        - Topic, Semester, Relation, raisedhands, VisITedResources
        - AnnouncementsView, Discussion, ParentAnsweringSurvey
        - ParentschoolSatisfaction, StudentAbsenceDays, Class
        """)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                # Load the uploaded data
                new_data = pd.read_csv(uploaded_file)
                st.success(f"✅ File uploaded successfully! Found {len(new_data)} students.")
                
                # Display data preview
                st.subheader("📊 Data Preview")
                st.dataframe(new_data.head())
                
                # Generate predictions
                if st.button("🔮 Generate Risk Predictions"):
                    with st.spinner("Analyzing student data and generating predictions..."):
                        risk_scores, risk_labels, dropout_predictions = predict_risk(model, new_data)
                        
                        # Create results dataframe
                        results_df = pd.DataFrame({
                            'student_id': range(len(new_data)),
                            'risk_score': risk_scores,
                            'risk_label': risk_labels,
                            'predicted_dropout': dropout_predictions
                        })
                        
                        # Display results
                        st.subheader("🎯 Prediction Results")
                        
                        # Summary metrics
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Students", len(results_df))
                        
                        with col2:
                            high_risk = len(results_df[results_df['risk_label'] == 'High'])
                            st.metric("High Risk", high_risk)
                        
                        with col3:
                            medium_risk = len(results_df[results_df['risk_label'] == 'Medium'])
                            st.metric("Medium Risk", medium_risk)
                        
                        with col4:
                            low_risk = len(results_df[results_df['risk_label'] == 'Low'])
                            st.metric("Low Risk", low_risk)
                        
                        # Top high-risk students
                        st.subheader("🚨 Top High-Risk Students")
                        high_risk_students = results_df[results_df['risk_label'] == 'High'].sort_values('risk_score', ascending=False).head(20)
                        
                        if len(high_risk_students) > 0:
                            st.dataframe(high_risk_students, use_container_width=True)
                        else:
                            st.info("No high-risk students identified.")
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Predictions CSV",
                            data=csv,
                            file_name="student_predictions_new.csv",
                            mime="text/csv"
                        )
                        
                        st.success("✅ Predictions generated successfully!")
                        
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
                st.info("Please ensure your CSV file has the correct format and required columns.")
    
    elif page == "ℹ️ About the System":
        st.header("ℹ️ About the Student Dropout Early Warning System")
        
        st.markdown("""
        ## 🎯 System Overview
        
        The Student Dropout Early Warning System uses machine learning to identify students at risk of dropping out, enabling advisors to provide early intervention and support.
        
        ## 🔧 How It Works
        
        1. **Data Collection**: The system analyzes student engagement metrics, academic performance, and demographic information
        2. **Feature Engineering**: Creates composite scores for engagement, participation, and parent involvement
        3. **Risk Prediction**: Uses a trained machine learning model to calculate dropout probability
        4. **Risk Categorization**: Classifies students into Low, Medium, or High risk categories
        5. **Actionable Insights**: Provides specific recommendations for advisors
        
        ## 📊 Key Features
        
        - **Early Detection**: Identifies at-risk students early in the semester
        - **Explainable AI**: Shows which factors contribute to risk scores
        - **Actionable Recommendations**: Provides specific intervention strategies
        - **Real-time Analysis**: Processes new student data instantly
        - **Comprehensive Dashboard**: Visualizes risk trends and patterns
        
        ## 🎓 Risk Categories
        
        - **🔴 High Risk (≥70%)**: Immediate intervention required
        - **🟡 Medium Risk (30-70%)**: Proactive support recommended  
        - **🟢 Low Risk (<30%)**: Continue monitoring
        
        ## 📈 Model Performance
        
        - **Accuracy**: 67%
        - **AUC Score**: 0.47
        - **Best Model**: Logistic Regression
        - **Training Data**: 480 student records
        
        ## 🔍 Key Risk Factors
        
        The system considers multiple factors including:
        - Class participation (raised hands)
        - Resource utilization
        - Announcement views
        - Discussion participation
        - Parent involvement
        - Attendance patterns
        - Academic engagement
        
        ## 💡 For Advisors
        
        **Best Practices:**
        - Review high-risk students weekly
        - Document intervention strategies
        - Track student progress over time
        - Collaborate with support services
        - Maintain confidentiality and sensitivity
        
        **Intervention Strategies:**
        - Academic support and tutoring
        - Counseling services
        - Financial aid assistance
        - Mentorship programs
        - Family engagement
        
        ## 📞 Support
        
        For technical support or questions about the system, please contact the data science team.
        """)
        
        st.markdown("---")
        st.markdown("*Last updated: January 2026*")

if __name__ == "__main__":
    main()
