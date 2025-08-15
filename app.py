import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --- SET PAGE CONFIG AS THE FIRST STREAMLIT COMMAND ---
st.set_page_config(page_title="Mortgage Predictor", page_icon="🏦", layout="wide")

# --- LOAD MODEL AND DATA ---
@st.cache_resource
def load_model():
    """Loads the model and column data from the joblib file."""
    try:
        data = joblib.load('model_data.joblib')
        return data['model'], data['columns'], data.get('training_info', {})
    except FileNotFoundError:
        return None, None, {}

model, model_columns, training_info = load_model()

# --- HEADER WITH ETHICS COMPLIANCE ---
st.title('🏦 Mortgage Application Predictor')

with st.expander("⚖️ Ethics, Transparency & Research Compliance - FULL DISCLOSURE", expanded=False):
    st.markdown("""
    ### 📊 Data Source & Methodology Transparency
    - **Primary Data**: Home Mortgage Disclosure Act (HMDA) public datasets
    - **Data URL**: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields
    - **Model Type**: Random Forest Classifier with SMOTE balancing
    - **Training Period**: Historical mortgage applications 
    - **Features Used**: 6 financial metrics (income, loan amount, DTI, LTV, property value, loan term)
    - **Target Variable**: Binary classification (Approved/Denied) based on HMDA action codes
    
    ### ⚠️ Critical Ethical Disclaimers & Limitations
    #### **Not for Actual Decision-Making**
    - This tool is **STRICTLY for educational and research purposes**
    - **Never use for actual lending decisions or financial advice**
    - Real mortgage approval involves 100+ factors not captured in this model
    
    #### **Historical Bias Acknowledgment** 
    - **Model reflects historical lending patterns** which may contain discriminatory practices
    - HMDA data includes periods when discriminatory lending was more prevalent
    - Predictions may perpetuate past inequities in lending decisions
    - This limitation is explicitly recognized in our research design
    
    #### **Technical Limitations**
    - Model trained on single data - not nationally representative
    - Missing critical factors: credit scores, employment history, asset reserves
    - Static model - doesn't reflect changing market conditions or lending standards
    - Simplified categorization of complex approval processes
    
    #### **Research Ethics Safeguards**
    - All data used is publicly available and anonymized
    - No personally identifiable information processed or stored
    - Results designed to educate, not influence actual lending decisions
    - Findings will contribute to academic understanding of AI bias in finance
    
    ### 🔍 Model Interpretability & Fairness
    - **Explainable AI**: Feature importance and decision rationale provided
    - **Bias Monitoring**: Ongoing analysis of model predictions for discriminatory patterns
    - **Actionable Insights**: Recommendations focus on financial health improvement, not circumventing legitimate screening
    
    ### 📋 Research Questions Being Addressed
    1. Which financial/demographic characteristics most influence mortgage approval?
    2. Can ML accurately predict loan outcomes using applicant data?
    3. What actionable steps can improve approval likelihood?
    4. Can rejection reasons be classified and predicted?
    
    ### 🎯 Intended Research Outcomes
    - Enhanced understanding of automated credit decision systems
    - Contribution to explainable AI in financial services research
    - Academic insights into bias detection and mitigation in ML models
    - Educational tool for understanding mortgage approval factors
    
    ### ⚖️ Your Rights as a User
    - This is voluntary research participation through tool usage
    - No personal data is collected, stored, or transmitted
    - You may discontinue use at any time
    - Results are for educational insight only
    
    **For questions about this research**: Contact Coventry University School of Science
    
    ---
    
    **FINAL REMINDER**: This prediction tool is a research instrument, not a substitute for professional financial advice. Always consult qualified mortgage professionals for actual loan applications.
    """)

# Research data handling statement
st.sidebar.markdown("""
---
**🔒 Data Privacy**: This tool processes inputs locally only. No personal information is stored or transmitted.

**📊 Research Note**: Usage patterns (not personal data) may be analyzed for research purposes.
""")

# Display error and stop if model not found
if model is None:
    st.error("Model file ('model_data.joblib') not found. Please ensure the model is trained and saved.")
    st.stop()

# Display model information if available
if training_info:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Samples", f"{training_info.get('total_samples', 'N/A'):,}")
    with col2:
        st.metric("Historical Approval Rate", f"{training_info.get('approval_rate', 0):.1%}")
    with col3:
        st.metric("Model Accuracy", f"{training_info.get('test_accuracy', 0):.1%}")

# --- USER INPUT SECTION ---
st.sidebar.header('📋 Application Details')

def user_input_features():
    """Creates sidebar widgets and returns user input as a dictionary."""
    
    st.sidebar.subheader("💰 Loan Information")
    loan_amount = st.sidebar.number_input(
        'Loan Amount ($)',
        min_value=10000,
        max_value=2000000,
        value=250000,
        step=5000,
        help="Total amount you want to borrow"
    )
    
    property_value = st.sidebar.number_input(
        'Property Value ($)',
        min_value=50000,
        max_value=5000000,
        value=400000,
        step=5000,
        help="Current market value of the property"
    )
    
    loan_term = st.sidebar.selectbox(
        'Loan Term (Years)',
        [15, 30],
        index=1,
        help="Length of the mortgage"
    )
    
    st.sidebar.subheader("💼 Financial Profile")
    annual_income = st.sidebar.number_input(
        "Annual Income ($000s)",
        min_value=20,
        max_value=500,
        value=96,
        step=5,
        help="Your gross annual income in thousands (e.g., 96 = $96,000)"
    )
    
    dti_ratio = st.sidebar.slider(
        'Debt-to-Income Ratio (%)',
        min_value=0,
        max_value=80,
        value=28,
        step=1,
        help="Percentage of monthly income that goes to debt payments"
    )
    
    # Calculate derived metrics
    ltv_ratio = (loan_amount / property_value) * 100 if property_value > 0 else 0
    annual_income_dollars = annual_income * 1000
    
    # Display calculated metrics with risk assessment
    st.sidebar.subheader("📈 Calculated Risk Metrics")
    
    # LTV Risk Assessment
    ltv_color = "normal"
    ltv_help = "Good LTV ratio"
    if ltv_ratio > 95:
        ltv_color = "inverse"
        ltv_help = "Very high risk - LTV > 95%"
    elif ltv_ratio > 80:
        ltv_color = "off"
        ltv_help = "High risk - LTV > 80%"
    
    st.sidebar.metric(
        "Loan-to-Value Ratio", 
        f"{ltv_ratio:.1f}%",
        help=ltv_help
    )
    
    # DTI Risk Assessment
    dti_help = "Good DTI ratio"
    if dti_ratio > 50:
        dti_help = "Very high risk - DTI > 50%"
    elif dti_ratio > 43:
        dti_help = "High risk - DTI > 43%"
    
    st.sidebar.metric(
        "Debt-to-Income Ratio", 
        f"{dti_ratio}%",
        help=dti_help
    )
    
    st.sidebar.metric("Annual Income", f"${annual_income_dollars:,.0f}")
    
    # Risk warnings
    if ltv_ratio > 80:
        st.sidebar.warning("⚠️ High LTV ratio may increase denial risk")
    if dti_ratio > 43:
        st.sidebar.warning("⚠️ High DTI ratio may increase denial risk")
    
    return {
        'loan_amount': loan_amount,
        'income': annual_income,
        'property_value': property_value,
        'loan_term': loan_term * 12,  # Convert to months
        'debt_to_income_ratio': dti_ratio,
        'loan_to_value_ratio': ltv_ratio
    }

# Get user input
input_data = user_input_features()

# --- MAIN PREDICTION INTERFACE ---
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader('📋 Application Summary')
    
    # Create a more detailed summary
    summary_df = pd.DataFrame([
        ["Loan Amount", f"${input_data['loan_amount']:,.0f}"],
        ["Property Value", f"${input_data['property_value']:,.0f}"],
        ["Annual Income", f"${input_data['income']*1000:,.0f}"],
        ["Loan Term", f"{input_data['loan_term']//12} years"],
        ["DTI Ratio", f"{input_data['debt_to_income_ratio']:.1f}%"],
        ["LTV Ratio", f"{input_data['loan_to_value_ratio']:.1f}%"]
    ], columns=["Metric", "Value"])
    
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

with col2:
    st.subheader('🔮 Get Prediction')
    predict_button = st.button('**Analyze Application**', type="primary", use_container_width=True)

# --- PREDICTION AND RESULTS ---
if predict_button:
    with st.spinner('Analyzing application using ML model...'):
        # Prepare data for prediction
        input_df = pd.DataFrame([input_data])
        input_df = input_df.reindex(columns=model_columns, fill_value=0)
        
        # Make prediction
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)
        
        st.subheader('🎯 Prediction Results')
        
        # Create results columns
        result_col1, result_col2 = st.columns([2, 1])
        
        with result_col1:
            if prediction[0] == 1:  # Denied
                confidence = prediction_proba[0][1] * 100
                st.error(f'**Prediction: LIKELY TO BE DENIED**')
                st.metric("Confidence Level", f"{confidence:.1f}%")
                
                # Detailed probability breakdown
                st.subheader("📊 Probability Breakdown")
                prob_df = pd.DataFrame({
                    'Outcome': ['Approved', 'Denied'],
                    'Probability': [f"{prediction_proba[0][0]:.1%}", f"{prediction_proba[0][1]:.1%}"]
                })
                st.dataframe(prob_df, hide_index=True)
                
            else:  # Approved
                confidence = prediction_proba[0][0] * 100
                st.success(f'**Prediction: LIKELY TO BE APPROVED**')
                st.metric("Confidence Level", f"{confidence:.1f}%")
                
                # Detailed probability breakdown
                st.subheader("📊 Probability Breakdown")
                prob_df = pd.DataFrame({
                    'Outcome': ['Approved', 'Denied'],
                    'Probability': [f"{prediction_proba[0][0]:.1%}", f"{prediction_proba[0][1]:.1%}"]
                })
                st.dataframe(prob_df, hide_index=True)
        
        with result_col2:
            # Horizontal bar chart for probability visualization
            fig = px.bar(
                x=[prediction_proba[0][0], prediction_proba[0][1]],
                y=['Approved', 'Denied'],
                orientation='h',
                color=['Approved', 'Denied'],
                color_discrete_map={'Approved': '#00cc44', 'Denied': '#ff4444'},
                title="Prediction Probabilities"
            )
            fig.update_layout(
                xaxis_title="Probability",
                yaxis_title="Outcome",
                height=300,
                margin=dict(t=40, b=20, l=20, r=20),
                showlegend=False
            )
            fig.update_traces(text=[f"{prediction_proba[0][0]:.1%}", f"{prediction_proba[0][1]:.1%}"], textposition='inside')
            st.plotly_chart(fig, use_container_width=True)
        
        # --- EXPLAINABLE AI FEATURES (Meeting Ethics Requirements) ---
        st.subheader('🔍 Decision Factors Analysis')
        
        # Feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'Factor': model_columns,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            # Show top factors
            fig_importance = px.bar(
                importance_df.head(6), 
                x='Importance', 
                y='Factor',
                orientation='h',
                title="Most Influential Factors in Decision"
            )
            st.plotly_chart(fig_importance, use_container_width=True)
        
        # --- ACTIONABLE RECOMMENDATIONS (Meeting Ethics Requirements) ---
        if prediction[0] == 1:  # Denied
            st.subheader("💡 Actionable Recommendations")
            st.write("Based on your application profile, here are specific steps that could improve approval chances:")
            
            recommendations = []
            
            # DTI-based recommendations
            if input_data['debt_to_income_ratio'] > 43:
                target_dti = 36
                monthly_income = (input_data['income'] * 1000) / 12
                current_debt = monthly_income * (input_data['debt_to_income_ratio'] / 100)
                target_debt = monthly_income * (target_dti / 100)
                debt_reduction = current_debt - target_debt
                recommendations.append(f"🎯 **Reduce monthly debt payments by ${debt_reduction:,.0f}** to achieve {target_dti}% DTI ratio")
            
            # LTV-based recommendations
            if input_data['loan_to_value_ratio'] > 80:
                target_ltv = 80
                target_loan = input_data['property_value'] * (target_ltv / 100)
                additional_down = input_data['loan_amount'] - target_loan
                recommendations.append(f"🎯 **Increase down payment by ${additional_down:,.0f}** to achieve {target_ltv}% LTV ratio")
            
            # Income-based recommendations
            income_to_debt_ratio = (input_data['income'] * 1000) / input_data['loan_amount']
            if income_to_debt_ratio < 0.3:
                target_income = input_data['loan_amount'] * 0.3
                income_increase = target_income - (input_data['income'] * 1000)
                recommendations.append(f"🎯 **Increase annual income by ${income_increase:,.0f}** or consider a smaller loan amount")
            
            # Display recommendations
            if recommendations:
                for i, rec in enumerate(recommendations, 1):
                    st.markdown(f"{i}. {rec}")
            else:
                st.info("Your financial ratios look reasonable. Consider improving credit score, employment history, or consulting with different lenders.")
            
            # Alternative strategies
            with st.expander("🔧 Additional Strategies"):
                st.markdown("""
                - **Improve Credit Score**: Pay down existing debts, avoid new credit inquiries
                - **Consider a Co-signer**: Someone with stronger finances
                - **Alternative Loan Programs**: FHA, VA, or first-time buyer programs
                - **Different Loan Terms**: Consider 15-year vs 30-year mortgages
                - **Shop Around**: Different lenders have different criteria
                - **Wait and Save**: Build up savings for larger down payment
                """)
        
        else:  # Approved
            st.subheader("🎉 Strengths of Your Application")
            
            strengths = []
            if input_data['debt_to_income_ratio'] <= 36:
                strengths.append("✅ **Excellent DTI ratio** - well below typical lending limits")
            elif input_data['debt_to_income_ratio'] <= 43:
                strengths.append("✅ **Good DTI ratio** - within acceptable lending standards")
            
            if input_data['loan_to_value_ratio'] <= 80:
                strengths.append("✅ **Conservative LTV ratio** - substantial down payment")
            elif input_data['loan_to_value_ratio'] <= 90:
                strengths.append("✅ **Reasonable LTV ratio** - adequate down payment")
            
            if (input_data['income'] * 1000) >= (input_data['loan_amount'] * 0.4):
                strengths.append("✅ **Strong income-to-loan ratio**")
            
            for strength in strengths:
                st.markdown(strength)
            
            if not strengths:
                st.success("Your application shows a good overall financial profile for mortgage approval!")

# --- EDUCATIONAL CONTENT (Meeting Ethics Transparency Requirements) ---
with st.expander("📚 Understanding Mortgage Approval Factors"):
    st.markdown("""
    ### Key Factors in Mortgage Approval
    
    **Debt-to-Income Ratio (DTI)**
    - Percentage of monthly income used for debt payments
    - Excellent: ≤36% | Good: 36-43% | High Risk: >43%
    
    **Loan-to-Value Ratio (LTV)**
    - Loan amount as percentage of property value
    - Excellent: ≤80% | Good: 80-90% | High Risk: >90%
    
    **Income Stability**
    - Consistent employment and income history
    - Ability to support mortgage payments
    
    **Credit Score (not included in this model)**
    - Payment history and creditworthiness
    - Typically 620+ required for conventional loans
    
    ### This Model's Approach
    This research model uses machine learning trained on historical HMDA data to identify patterns in mortgage approvals. It focuses on quantifiable financial metrics but does not include:
    - Credit scores
    - Employment history
    - Asset reserves
    - Property type/location specifics
    - Current market conditions
    """)

# --- RESEARCH ATTRIBUTION ---
st.markdown("---")
st.markdown("""
<small>
Thank you for using
</small>
""", unsafe_allow_html=True)