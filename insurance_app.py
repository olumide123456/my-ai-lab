import os
import streamlit as st
import json
import pandas as pd
from pypdf import PdfReader
from dotenv import load_dotenv
from groq import Groq

# 1. SETUP & TOOLS
st.set_page_config(page_title="BrokerShield AI", page_icon="🛡️", layout="wide")
load_dotenv()

# --- STEP 1: INITIALIZATION (The "Safety Check" for the backpack) ---
if "policy_data" not in st.session_state:
    st.session_state.policy_data = []

@st.cache_resource
def init_ai():
    return Groq(api_key=os.getenv("GROQ_API_KEY"))

client = init_ai()

# 2. THE EXTRACTION FUNCTION (The "Data Clerk" with Quotes)
def extract_policy_data(text):
    extraction_prompt = f"""
    You are an Insurance Auditor. 
    
    STEP 1: Analyze the text for any conditions or sub-limits.
    STEP 2: Extract the Big Three values.
    
    Return a JSON object with this structure:
    {{
      "reasoning": "Explain your logic for picking these specific numbers here",
      "limit": {{ "value": "", "quote": "" }},
      "deductible": {{ "value": "", "quote": "" }},
      "premium": {{ "value": "", "quote": "" }}
    }}

    TEXT:
    {text[:6000]} 
    """

    response = client.chat.completions.create(
        messages=[{"role": "user", "content": extraction_prompt}],
        model="llama-3.3-70b-versatile",
        temperature=0.0, # We keep this at 0 for "Accountant Mode"
        response_format={ "type": "json_object" }
    )
    return json.loads(response.choices[0].message.content)

# 3. THE UI LAYOUT
st.title("🛡️ BrokerShield: Policy Intelligence")
st.markdown("Automated Extraction & Comparison with Source Verification")

# SIDEBAR: The Uploader
with st.sidebar:
    st.header("📂 Policy Upload")
    uploaded_files = st.file_uploader("Upload Policy PDFs", type="pdf", accept_multiple_files=True)
    
    if st.button("Run Policy Analysis"):
        if uploaded_files:
            with st.spinner("Analyzing Documents..."):
                for file in uploaded_files:
                    reader = PdfReader(file)
                    content = ""
                    # Grab first two pages for the summary
                    for i in range(min(2, len(reader.pages))):
                        content += reader.pages[i].extract_text()
                    
                    # Run Extraction
                    data = extract_policy_data(content)
                    data['filename'] = file.name
                    
                    # Save to our "backpack"
                    st.session_state.policy_data.append(data)
            st.success("Analysis Complete!")
        else:
            st.error("Please upload at least one PDF.")
    
    if st.button("Clear All Data"):
        st.session_state.policy_data = []
        st.rerun()

# 4. THE DASHBOARD
st.subheader("📋 Policy Comparison Dashboard")

if st.session_state.policy_data:
    # Display Visual Metrics with Quotes
    for policy in st.session_state.policy_data:
        with st.expander(f"📄 View Details: {policy['filename']}", expanded=True):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Coverage Limit", policy['limit']['value'])
                st.caption(f"Source: _{policy['limit']['quote']}_")
                
            with col2:
                st.metric("Deductible", policy['deductible']['value'])
                st.caption(f"Source: _{policy['deductible']['quote']}_")
                
            with col3:
                st.metric("Annual Premium", policy['premium']['value'])
                st.caption(f"Source: _{policy['premium']['quote']}_")

    st.markdown("---")
    
    # 5. EXPORT TO CSV SECTION
    st.subheader("📊 Export Results")
    
    # Convert our list of dicts to a clean Table (DataFrame)
    export_list = []
    for p in st.session_state.policy_data:
        export_list.append({
            "Policy Name": p['filename'],
            "Limit": p['limit']['value'],
            "Deductible": p['deductible']['value'],
            "Premium": p['premium']['value']
        })
    
    df = pd.DataFrame(export_list)
    st.dataframe(df, use_container_width=True) # Show the table on screen

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Comparison Table (CSV)",
        data=csv,
        file_name="broker_policy_comparison.csv",
        mime="text/csv",
    )
else:
    st.info("Your dashboard is empty. Please upload policies in the sidebar to begin.")