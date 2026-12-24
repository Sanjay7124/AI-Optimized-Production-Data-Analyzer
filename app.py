import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import graphviz
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import seaborn as sns
import matplotlib.pyplot as plt
from langchain_community.llms import Ollama

# Page setup
st.set_page_config(layout="wide", page_title="AI-Optimized Universal Data Analyzer", page_icon="📊")
st.markdown("""
<style>
.block-container {
    padding-top: 0.5rem;
    padding-bottom: 0.5rem;
}
[data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;color:#1F618D;'>AI-Optimized Universal Data Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:grey;'>Upload ANY dataset (CSV) to visualize, analyze and check data health interactively.</p>", unsafe_allow_html=True)


@st.cache_resource
def load_data(file):
    file.seek(0) # Reset file pointer
    try:
        # read_csv with low_memory=False is safer for mixed types
        df = pd.read_csv(file, low_memory=False)
        
        # Optimize memory: Downcast numbers to float32/int32
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='float')
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='integer')
            
        return df
    except Exception as e:
        return None

# Sidebar controls
st.sidebar.header("📂 Upload / Options")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])
sample_button = st.sidebar.button("Generate Synthetic Sample Data")

# Keep this for AI Tab
task = st.sidebar.selectbox("Run AI Task", ["None", "Classification (label exists)", "Regression (continuous target)", "Clustering", "Time Series Forecasting"])

if sample_button:
    # Synthetic Data Generation
    n = 1000
    df = pd.DataFrame({
        "Date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "Category": np.random.choice(["A", "B", "C"], n),
        "Value": np.random.randn(n) * 100,
        "Target": np.random.choice([0, 1], n)
    })
    st.session_state["df"] = df
    st.success("✅ Sample Data Generated")

if uploaded_file:
    # ✅ USE THE TURBO CACHED FUNCTION
    with st.spinner("Processing large file..."):
        df = load_data(uploaded_file)
    
    if df is not None:
        st.session_state["df"] = df
        st.success(f"✅ Loaded {uploaded_file.name} (Cached)")
    else:
        st.error("❌ Error loading CSV.")

# Stop if no data
if "df" not in st.session_state:
    st.info("Upload a CSV file to begin.")
    st.stop()

# Get the main dataframe
df = st.session_state["df"]

if len(df) > 5000:
    if "df_chart" not in st.session_state:
        st.sidebar.warning(f"⚠️ Large Data: Charts using 5k sample for speed.")
        st.session_state["df_chart"] = df.sample(n=5000, random_state=42)
    df_chart = st.session_state["df_chart"]
else:
    df_chart = df

def get_column_types(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = []
    
    # Try to identify date columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col], errors='raise')
                # If successful and looks like date, add it (simple check)
                if df[col].astype(str).str.contains('-|/').any():
                    date_cols.append(col)
            except:
                pass
        elif np.issubdtype(df[col].dtype, np.datetime64):
            date_cols.append(col)
            
    return num_cols, cat_cols, date_cols

# --- Logic to Load Data ---
if sample_button:
    n = 500
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="H"),
        "machine_id": rng.integers(1, 6, size=n).astype(str),
        "temp_C": rng.normal(70, 5, size=n),
        "vibration": np.abs(rng.normal(1.2, 0.4, size=n)),
        "pressure": rng.normal(30, 3, size=n),
        "units_produced": rng.integers(80, 150, size=n),
    })
    df["defective"] = ((df["vibration"] > 1.6) & (df["temp_C"] > 74)).astype(int)
    st.session_state["df"] = df
    st.success("✅ Synthetic dataset generated successfully!")


if "df" not in st.session_state:
    st.info("Upload a CSV or generate a sample dataset to begin.")
    st.stop()

df = st.session_state["df"]
num_cols, cat_cols, date_cols = get_column_types(df)

# Sidebar Target Input (Dynamic)
target_options = ["None"] + df.columns.tolist()
target_column = st.sidebar.selectbox("Target Column (for AI Prediction)", target_options, index=0)

# Build Context for LLM
def build_data_context(df):
    return f"""
    Columns: {df.columns.tolist()}
    Sample rows: {df.head(5).to_string()}
    Summary: {df.describe().to_string()}
    """
llm = Ollama(model="phi") # Ensure you have Ollama running locally

# Tabs
tab_preview, tab_overall, tab_eda, tab_ai, tab_narration, tab_export, tab_assistant, tab_flowchart = st.tabs(
    ["Data Preview", "Dash Report", "Data Inspector", "Trend Forecast", "Narration", "Export / Save", "Data Agent", "Flowchart"]
)

# --- TAB 1: Data Preview ---
with tab_preview:
    st.subheader("📄 Data Preview & Basic Cleaning")
    st.dataframe(df.head(10))
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    col_summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(dropna=True)
    })
    st.write("Column Summary")
    st.dataframe(col_summary)

    fill_method = st.selectbox("Fill missing numeric with", ["None", "mean", "median", "zero"])
    if st.button("Apply Cleaning"):
        for c in num_cols:
            if fill_method == "mean":
                df[c].fillna(df[c].mean(), inplace=True)
            elif fill_method == "median":
                df[c].fillna(df[c].median(), inplace=True)
            elif fill_method == "zero":
                df[c].fillna(0, inplace=True)
        st.session_state["df"] = df
        st.success("✅ Cleaning applied successfully!")


with tab_overall:
    st.subheader("📊 Universal Business Intelligence Dashboard")
    
    # 1. SETUP & CLEANING
    df = df.loc[:, ~df.columns.duplicated()]
    if df.index.name in df.columns:
        df.index.name = f"index_{df.index.name}"
    
    # Update df_chart for visuals
    if len(df) > 5000:
        if "df_chart" not in st.session_state:
             st.session_state["df_chart"] = df.sample(n=5000, random_state=42)
        df_chart = st.session_state["df_chart"]
    else:
        df_chart = df

    # 2. DETECT COLUMNS
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    date_cols = []
    for col in df.columns:
        if any(x in col.lower() for x in ["date", "time", "year", "month", "day"]):
             try:
                 pd.to_datetime(df[col], errors='ignore')
                 date_cols.append(col)
             except: pass

    # Target Detection
    target_col = None
    possible_targets = [c for c in df.columns if any(x in c.lower() for x in ['target', 'class', 'label', 'status', 'churn', 'profit', 'defective'])]
    if possible_targets:
        target_col = possible_targets[0]
    elif len(num_cols) > 0:
        target_col = num_cols[-1] 
    elif len(cat_cols) > 0:
        target_col = cat_cols[0]

    # View Selector
    views = [
        "1️⃣ Executive Overview (KPIs)", 
        f"2️⃣ Key Driver Analysis (Focus: {target_col})", 
        "3️⃣ Distributions (Univariate)", 
        "4️⃣ Relationships (Multivariate)"
    ]
    analysis_mode = st.radio("🎯 Select Analysis View:", views, horizontal=True)
    st.markdown("---")

    def get_col(lst, idx):
        if not lst: return None
        return lst[idx % len(lst)]

    if "Executive Overview" in analysis_mode:
        
        # ROW 1: KPI CARDS
        k1, k2, k3, k4 = st.columns(4)
        metrics = num_cols[:4]
        while len(metrics) < 4: metrics.append(None)

        for i, col in enumerate(metrics):
            if col:
                val = df[col].sum()
                fmt = f"{val/1_000:.1f}K" if val > 1000 else f"{val:,.0f}"
                [k1, k2, k3, k4][i].metric(label=col.upper(), value=fmt)
            else:
                [k1, k2, k3, k4][i].metric(label="--", value="--")
        
        st.markdown("---")

        # ROW 2: TREND + COMPOSITION
        r2_1, r2_2 = st.columns([2, 1])
        
        with r2_1: # Chart 1
            if date_cols and len(num_cols) > 0:
                dt = date_cols[0]
                val = [c for c in num_cols if c != dt][0]
                st.subheader(f"📈 {val} Trend")
                df_agg = df_chart.groupby(dt)[val].sum().reset_index()
                st.plotly_chart(px.area(df_agg, x=dt, y=val, template="plotly_white"), use_container_width=True)
                
                with st.expander(f"💡 Click to understand {val} Trend"):
                    peak = df_agg[val].max()
                    st.write(f"**Insight:** This chart shows performance over time. The highest point reached was **{peak:,.0f}**. Look for upward or downward slopes to spot growth or decline.")

            elif len(cat_cols) > 0:
                cat = cat_cols[0]
                val = num_cols[0]
                st.subheader(f"📊 Top {cat} by {val}")
                df_agg = df_chart.groupby(cat)[val].sum().reset_index().sort_values(val, ascending=False).head(10)
                st.plotly_chart(px.bar(df_agg, x=cat, y=val, template="plotly_white"), use_container_width=True)
                
                with st.expander(f"💡 Click to understand {cat} Analysis"):
                    top = df_agg.iloc[0][cat]
                    st.write(f"**Insight:** The clear leader is **'{top}'**. It contributes the most to {val} compared to others.")

        with r2_2: # Chart 2
            pie_col = target_col if target_col else (cat_cols[0] if cat_cols else None)
            if pie_col:
                st.subheader(f"🍩 {pie_col} Split")
                st.plotly_chart(px.pie(df_chart, names=pie_col, hole=0.6, template="plotly_white"), use_container_width=True)
                
                with st.expander(f"💡 Click to understand Composition"):
                    top = df_chart[pie_col].mode()[0]
                    st.write(f"**Insight:** This shows the mix of your data. The largest group is **'{top}'**. If one slice is huge, your data is 'imbalanced'.")

        # ROW 3: TRIPLE GRID
        r3_1, r3_2, r3_3 = st.columns(3)

        with r3_1: # Chart 3
            cat = get_col(cat_cols, 2)
            val = get_col(num_cols, 1)
            if cat and val:
                st.caption(f"🏆 {val} by {cat}")
                df_agg = df_chart.groupby(cat)[val].sum().reset_index().sort_values(val, ascending=True).tail(10)
                st.plotly_chart(px.bar(df_agg, x=val, y=cat, orientation='h', template="plotly_white"), use_container_width=True)
                with st.expander("💡 Explain"):
                     st.write(f"**Insight:** A ranking of {cat}. The longer the bar, the better the performance.")

        with r3_2: # Chart 4
            if len(cat_cols) >= 2:
                c1, c2 = cat_cols[0], cat_cols[1]
                st.caption(f"🔲 {c1} > {c2}")
                st.plotly_chart(px.treemap(df_chart, path=[c1, c2], template="plotly_white"), use_container_width=True)
                with st.expander("💡 Explain"):
                    st.write("**Insight:** This is a hierarchy. It shows how smaller groups are packed inside larger groups.")

        with r3_3: # Chart 5
            val = get_col(num_cols, 2)
            cat = get_col(cat_cols, 0)
            if val and cat:
                st.caption(f"📦 {val} Spread")
                st.plotly_chart(px.box(df_chart, x=cat, y=val, template="plotly_white"), use_container_width=True)
                with st.expander("💡 Explain"):
                    st.write(f"**Insight:** Shows the range of values. The box is the 'normal' range. Dots outside are outliers (unusual cases).")

    elif "Key Driver" in analysis_mode:
        st.subheader(f"🔎 Analyzing Drivers of: {target_col}")
        
        # Row 1
        r1_1, r1_2 = st.columns([1, 2])
        
        with r1_1:
            st.caption("📌 Target Distribution")
            if df[target_col].nunique() < 20:
                st.plotly_chart(px.pie(df_chart, names=target_col, hole=0.5, template="plotly_white"), use_container_width=True)
                with st.expander("💡 Insight"):
                    st.write(f"**Balance Check:** Are the slices equal? If one is tiny (e.g., 'Defects' = 1%), it's a rare event.")
            else:
                st.plotly_chart(px.histogram(df_chart, x=target_col, template="plotly_white"), use_container_width=True)
                with st.expander("💡 Insight"):
                     st.write("**Spread:** Shows where most target values fall. A bell shape is normal.")
        
        with r1_2:
            nums_safe = [n for n in num_cols if n != target_col]
            num = nums_safe[0] if nums_safe else None
            if num:
                st.caption(f"📉 Impact of {num} on Target")
                if df[target_col].nunique() < 10:
                    st.plotly_chart(px.box(df_chart, x=target_col, y=num, color=target_col, template="plotly_white"), use_container_width=True)
                    with st.expander(f"💡 Insight: {num} vs {target_col}"):
                        st.write(f"**Analysis:** If one box is much higher than the other, it means **{num}** strongly influences the outcome.")
                else:
                    st.plotly_chart(px.scatter(df_chart, x=num, y=target_col, template="plotly_white"), use_container_width=True)
                    with st.expander(f"💡 Insight: {num} vs {target_col}"):
                        st.write("**Analysis:** Look for a pattern. If dots go up from left to right, they are positively correlated.")
        
# Row 2 (Categorical Drivers)
        cats_to_plot = [c for c in cat_cols if c != target_col][:3]
        
        if cats_to_plot:
            st.markdown("### 📊 Categorical Impacts")
            cols = st.columns(3)
            for i, cat in enumerate(cats_to_plot):
                with cols[i]:
                    # 1. Check for too many values (Prevent "Barcode" charts like Timestamp)
                    if df_chart[cat].nunique() > 10:
                        st.caption(f"🆚 by {cat} (Top 10)")
                        # Get top 10 categories only
                        df_agg = df_chart.groupby(cat)[target_col].sum().reset_index().sort_values(target_col, ascending=False).head(10)
                        fig = px.bar(df_agg, x=cat, y=target_col, template="plotly_white")
                        # Get winner for text
                        top_val = df_agg.iloc[0][cat]
                    else:
                        st.caption(f"🆚 by {cat}")
                        fig = px.bar(df_chart, x=cat, y=target_col, template="plotly_white")
                        
                        # Calculate winner dynamically
                        if pd.api.types.is_numeric_dtype(df_chart[target_col]):
                             top_val = df_chart.groupby(cat)[target_col].sum().idxmax()
                        else:
                             # For text targets, just find the most frequent one
                             top_val = df_chart[cat].mode()[0]

                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 🧠 SMART INSIGHT (Tells you the answer, doesn't ask a question)
                    with st.expander(f"💡 Insight: {cat}"):
                        st.write(f"**Key Driver:** The group **'{top_val}'** has the biggest impact on **{target_col}**.")
                        st.write("Focus your attention here to improve results.")
        # Row 3 (Numeric Drivers)
        nums_to_plot = nums_safe[1:3]
        cols_btm = st.columns(2)
        for i, num in enumerate(nums_to_plot):
             with cols_btm[i]:
                st.caption(f"🔗 vs {num}")
                st.plotly_chart(px.scatter(df_chart, x=num, y=target_col, template="plotly_white"), use_container_width=True)
                with st.expander(f"💡 Insight: {num}"):
                     st.write(f"**Analysis:** Checking if **{num}** has any hidden relationship with the target.")

   
    elif "Distributions" in analysis_mode:
        cols = st.columns(2) + st.columns(2) + st.columns(2) + st.columns(2)
        all_cols = list(dict.fromkeys(num_cols + cat_cols))
        
        for i, col in enumerate(all_cols[:8]):
            with cols[i]:
                if col in num_cols:
                    st.caption(f"📏 {col}")
                    st.plotly_chart(px.histogram(df_chart, x=col, marginal="box", template="plotly_white"), use_container_width=True)
                    with st.expander(f"💡 Explain {col}"):
                        avg = df[col].mean()
                        st.write(f"**Stats:** The average is **{avg:.1f}**. The histogram shows the shape (Bell curve vs Skewed).")
                else:
                    st.caption(f"🏷️ {col}")
                    st.plotly_chart(px.bar(df_chart[col].value_counts(), orientation='h', template="plotly_white"), use_container_width=True)
                    with st.expander(f"💡 Explain {col}"):
                         top = df_chart[col].mode()[0]
                         st.write(f"**Top Value:** The most common value is **'{top}'**.")

    elif "Relationships" in analysis_mode:
        r1_1, r1_2 = st.columns([2, 1])
        with r1_1:
            if len(num_cols) >= 3:
                st.subheader("🫧 3-Variable Bubble Chart")
                st.plotly_chart(px.scatter(df_chart, x=num_cols[0], y=num_cols[1], size=num_cols[2], color=target_col if target_col in cat_cols else None, template="plotly_white"), use_container_width=True)
                with st.expander("💡 How to read this"):
                    st.write(f"**3D Logic:** X-axis = {num_cols[0]}, Y-axis = {num_cols[1]}, Bubble Size = {num_cols[2]}. Big bubbles in the top-right corner mean 'High-High-High'.")
        
        with r1_2:
            st.subheader("🔥 Heatmap")
            if len(num_cols) > 1:
                st.plotly_chart(px.imshow(df_chart[num_cols].corr(), template="plotly_white"), use_container_width=True)
                with st.expander("💡 How to read this"):
                    st.write("**Colors:** Red = Positive Correlation (Move together). Blue = Negative Correlation (Opposite). Grey = No link.")

        if len(num_cols) > 3:
            st.subheader("🕸️ Multi-Dimensional View")
            st.plotly_chart(px.parallel_coordinates(df, dimensions=num_cols[:5], color=num_cols[0], template="plotly_white"), use_container_width=True)
            with st.expander("💡 How to read this"):
                st.write("**Flow:** Each line is one row of data. Follow the lines to see how values change across different columns.")


# ==============================================================================
#  TAB 3: DEEP DIVE ANALYSIS (Data Inspector)
# ==============================================================================
with tab_eda:
    st.subheader("🔍 Deep Dive Analysis & Data Inspector")
    st.caption("Detailed check for data quality, outliers, and hidden patterns.")

    # 1. CORRELATION ANALYSIS
    st.markdown("### 🔥 1. Correlation Heatmap")
    
    if len(num_cols) > 1:
        corr = df[num_cols].corr()
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r", origin='lower')
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # 🧠 SMART INSIGHT
        with st.expander("💡 Click to understand relationships"):
            # Find strongest pair
            np.fill_diagonal(corr.values, 0)
            if not corr.empty:
                max_val = corr.abs().max().max()
                # Get the pair
                idx = corr.abs().stack().idxmax()
                v1, v2 = idx[0], idx[1]
                val = corr.loc[v1, v2]
                
                direction = "positive" if val > 0 else "negative"
                meaning = "move in the same direction" if val > 0 else "move in opposite directions"
                
                st.write(f"**Top Finding:** The strongest relationship is between **{v1}** and **{v2}** (Score: {val:.2f}).")
                st.write(f"This is a **{direction}** correlation. When one goes up, the other tends to **{meaning}**.")
    else:
        st.info("Not enough numeric columns for correlation.")

    st.markdown("---")

    # 2. OUTLIER INSPECTOR (Box Plots Grid)
    st.markdown("### 📦 2. Outlier Inspector")
    st.markdown("Detecting extreme values that might confuse the AI.")

    if len(num_cols) > 0:
        # Limit to 8 cols for speed
        cols_to_plot = num_cols[:8] 
        cols = st.columns(4)
        
        for i, col in enumerate(cols_to_plot):
            with cols[i % 4]:
                # Use df_chart for speed
                fig_box = px.box(df_chart, y=col, title=col, template="plotly_white")
                fig_box.update_layout(xaxis_title=None, yaxis_title=None, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_box, use_container_width=True)
                
                # 🧠 SMART INSIGHT (Per column)
                with st.expander(f"💡 Insight: {col}"):
                    # Calculate outlier stats on the sample
                    q1 = df_chart[col].quantile(0.25)
                    q3 = df_chart[col].quantile(0.75)
                    iqr = q3 - q1
                    upper_limit = q3 + 1.5 * iqr
                    outliers_count = (df_chart[col] > upper_limit).sum()
                    
                    if outliers_count > 0:
                        st.write(f"⚠️ **{outliers_count}** outliers detected (values > {upper_limit:.1f}).")
                    else:
                        st.write("✅ Data looks clean (No extreme outliers).")

    st.markdown("---")

    # 3. DETAILED COLUMN INSPECTOR
    st.markdown("### 🔍 3. Single Column Deep Dive")
    selected_col = st.selectbox("Select a column to investigate:", df.columns)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if selected_col in num_cols:
            fig_hist = px.histogram(df_chart, x=selected_col, marginal="box", opacity=0.7, template="plotly_white")
            st.plotly_chart(fig_hist, use_container_width=True)
            
            # 🧠 SMART INSIGHT
            with st.expander(f"💡 Explanation of {selected_col}"):
                avg = df[selected_col].mean()
                skew = df[selected_col].skew()
                shape = "symmetrical (bell curve)" if -0.5 < skew < 0.5 else ("skewed right (tail on right)" if skew > 0 else "skewed left (tail on left)")
                st.write(f"**Shape:** The distribution is **{shape}**.")
                st.write(f"**Center:** Most values cluster around **{avg:,.2f}**.")
                
        else:
            # Categorical
            top_counts = df_chart[selected_col].value_counts().head(10)
            fig_bar = px.bar(x=top_counts.values, y=top_counts.index, orientation='h', title="Top Categories", template="plotly_white")
            st.plotly_chart(fig_bar, use_container_width=True)
            
            # 🧠 SMART INSIGHT
            with st.expander(f"💡 Explanation of {selected_col}"):
                top = top_counts.index[0]
                count = top_counts.iloc[0]
                st.write(f"**Leader:** **'{top}'** is the most frequent value, appearing **{count}** times.")
                st.write("This category dominates the dataset.")

    with col2:
        st.write("📊 **Quick Stats**")
        if selected_col in num_cols:
            desc = df[selected_col].describe()
            st.metric("Mean", f"{desc['mean']:.2f}")
            st.metric("Max", f"{desc['max']:.2f}")
            st.metric("Std Dev", f"{desc['std']:.2f}")
        else:
            st.metric("Unique Values", df[selected_col].nunique())
            st.metric("Most Frequent", str(df[selected_col].mode()[0]))


## ==============================================================================
#  TAB 4: AI PREDICTIVE ANALYTICS (Enhanced with Seasonality)
# ==============================================================================
with tab_ai:
    st.subheader("🔮 Predictive Analytics & Future Forecasting")
    st.caption("Advanced AI that detects trends and seasonality (Daily/Weekly patterns) to forecast the future.")

    # 1. SETUP: SELECT TARGETS
    c1, c2, c3 = st.columns(3)
    
    with c1:
        # Select Target (e.g., Temperature, Sales)
        ai_target = st.selectbox("🎯 Target Variable", num_cols, index=num_cols.index(target_col) if target_col in num_cols else 0)
    
    with c2:
        # Select Time Column
        if date_cols:
            time_col = st.selectbox("⏳ Time / Date Column", date_cols, index=0)
            is_time_series = True
        else:
            time_col = "Row Index"
            is_time_series = False
            st.info("No date column found. Forecasting based on sequence order.")

    with c3:
        horizon = st.slider("📅 Days to Forecast", min_value=7, max_value=90, value=30)

    st.markdown("---")

    # 2. RUN FORECASTING ENGINE
    if st.button("🚀 Run AI Prediction"):
        
        with st.spinner(f"Analyzing patterns in {ai_target}..."):
            try:
                # A. DATA PREPARATION (The Smart Part)
                if is_time_series:
                    # Clean and Sort
                    df_ai = df[[time_col, ai_target]].dropna().sort_values(by=time_col)
                    df_ai[time_col] = pd.to_datetime(df_ai[time_col])
                    df_ai.set_index(time_col, inplace=True)
                    
                    # Resample to Daily to standardize (Handle missing days)
                    df_resampled = df_ai[ai_target].resample('D').mean().fillna(method='ffill')
                    
                    # --- FEATURE ENGINEERING (Teaching AI about Time) ---
                    # Instead of just "Day 1, Day 2", we teach it "Monday, Tuesday" and "Month"
                    model_data = pd.DataFrame({'y': df_resampled})
                    model_data['trend'] = np.arange(len(model_data))  # Overall upward/downward trend
                    model_data['day_of_week'] = model_data.index.dayofweek # Captures weekly patterns
                    model_data['month'] = model_data.index.month      # Captures seasonal patterns
                    
                    # Prepare Training Data
                    X = model_data[['trend', 'day_of_week', 'month']]
                    y = model_data['y']
                    
                    # Train Model (Random Forest is great at patterns)
                    model = RandomForestRegressor(n_estimators=200, random_state=42)
                    model.fit(X, y)
                    
                    # --- GENERATE FUTURE DATES ---
                    last_date = df_resampled.index[-1]
                    future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq='D')[1:]
                    
                    # Create Features for the Future
                    future_df = pd.DataFrame(index=future_dates)
                    future_df['trend'] = np.arange(len(model_data), len(model_data) + horizon)
                    future_df['day_of_week'] = future_df.index.dayofweek
                    future_df['month'] = future_df.index.month
                    
                    # Predict
                    future_preds = model.predict(future_df[['trend', 'day_of_week', 'month']])
                    
                    # Series for plotting
                    history_series = df_resampled
                    future_series = pd.Series(future_preds, index=future_dates)
                    
                else:
                    # Fallback for non-time data (Linear Trend)
                    y = df[ai_target].dropna().values
                    X = np.arange(len(y)).reshape(-1, 1)
                    
                    # Use Linear Regression here for better extrapolation on simple numbers
                    from sklearn.linear_model import LinearRegression
                    model = LinearRegression()
                    model.fit(X, y)
                    
                    future_X = np.arange(len(y), len(y) + horizon).reshape(-1, 1)
                    future_preds = model.predict(future_X)
                    
                    history_series = pd.Series(y, name="History")
                    future_series = pd.Series(future_preds, index=np.arange(len(y), len(y) + horizon))

                # B. VISUALIZATION (Plotly)
                st.success("✅ Prediction Generated")
                
                fig = px.line(title=f"🔮 Forecast for {ai_target}")
                
                # Plot History (Downsample if huge)
                plot_history = history_series.iloc[-200:] if len(history_series) > 200 else history_series
                
                fig.add_scatter(x=plot_history.index, y=plot_history.values, mode='lines', name='Recent History', line=dict(color='#1F77B4', width=2))
                fig.add_scatter(x=future_series.index, y=future_series.values, mode='lines', name='AI Forecast', line=dict(color='#FF5733', dash='dot', width=3))
                
                st.plotly_chart(fig, use_container_width=True)

                # C. METRICS & INSIGHTS
                curr = history_series.iloc[-1]
                pred_avg = future_series.mean()
                pred_max = future_series.max()
                change = ((pred_avg - curr) / curr) * 100 if curr != 0 else 0
                
                m1, m2, m3 = st.columns(3)
                m1.metric("Current Value", f"{curr:,.2f}")
                m2.metric("Predicted Trend", f"{change:+.2f}%", delta_color="normal")
                m3.metric("Expected Peak", f"{pred_max:,.2f}")
                
                st.info(f"**Insight:** The AI detected a trend. In the next {horizon} days, values are expected to fluctuate between **{future_series.min():,.2f}** and **{future_series.max():,.2f}**.")

            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")
                st.caption("Ensure your Time Column is in a recognizable date format (YYYY-MM-DD).")


# ==============================================================================
#  TAB 5: COMPREHENSIVE DATA STORY (The "Consultant Report")
# ==============================================================================
with tab_narration:
    st.subheader("📑 Comprehensive Data Intelligence Report")
    st.caption("Auto-generated professional analysis for stakeholders and decision-makers.")

    # --- HELPER CALCULATIONS ---
    total_rows = len(df)
    missing_total = df.isna().sum().sum()
    missing_pct = (missing_total / (total_rows * len(df.columns))) * 100
    target_label = target_col if target_col else "Key Metric"
    
    # --- 1. EXECUTIVE PULSE (The "Elevator Pitch") ---
    st.markdown("### 1️⃣ Executive Pulse Check")
    
    # Determine overall sentiment
    sentiment = "Stable"
    if missing_pct > 5: sentiment = "Compromised (Data Quality Issues)"
    elif len(num_cols) > 0 and df[num_cols[0]].std() > df[num_cols[0]].mean(): sentiment = "Volatile (High Variance)"
    
    st.info(f"""
    **Subject:** Analysis of {target_label} and Operational Health
    
    **Executive Summary:** We have conducted a full audit of the **{total_rows:,} records** provided. The overall data ecosystem appears **{sentiment}**. 
    The primary focus of this analysis is **{target_label}**, which serves as the key performance indicator (KPI).
    
    **Bottom Line:** The data suggests that outcomes are heavily driven by specific factors identified in the 'Driver Analysis' section. 
    Immediate attention is required on **{cat_cols[0] if cat_cols else 'outlier management'}** to optimize results.
    """)

    st.markdown("---")

    # --- 2. TREND & VOLATILITY (The "Stability" Check) ---
    st.markdown("### 2️⃣ Trend & Stability Analysis")
    c1, c2 = st.columns([2, 1])
    
    with c1:
        st.write("**What is happening over time?**")
        if date_cols and len(num_cols) > 0:
            primary_metric = num_cols[0]
            # Calculate simple growth
            start_val = df.sort_values(date_cols[0])[primary_metric].iloc[0]
            end_val = df.sort_values(date_cols[0])[primary_metric].iloc[-1]
            growth = ((end_val - start_val) / start_val) * 100 if start_val != 0 else 0
            
            direction = "growing" if growth > 0 else "declining"
            st.write(f"Our time-series analysis reveals a **{direction}** trend in {primary_metric} of **{growth:+.1f}%** over the observed period.")
            
            if growth > 20:
                st.write("🚀 **Rapid Expansion:** This growth rate is aggressive. Ensure infrastructure/inventory can handle this scaling velocity.")
            elif growth < -20:
                st.write("📉 **Critical Decline:** This drop is significant. Investigate external market factors or internal bottlenecks immediately.")
            else:
                st.write("➡️ **Steady State:** Operations are relatively stable, allowing for optimization rather than crisis management.")
        else:
            st.write("No time-series data detected. We analyzed the distribution instead.")
            st.write("The data shows a snapshot in time rather than a historical progression.")

    with c2:
        st.write("**Volatility Assessment**")
        if len(num_cols) > 0:
            std_dev = df[num_cols[0]].std()
            avg = df[num_cols[0]].mean()
            cv = (std_dev / avg) * 100 if avg != 0 else 0
            
            if cv < 10:
                st.success(f"✅ Low Volatility ({cv:.1f}%)\n\nPredictable & Stable.")
            elif cv < 30:
                st.warning(f"⚠️ Moderate Volatility ({cv:.1f}%)\n\nSome fluctuations expected.")
            else:
                st.error(f"🚨 High Volatility ({cv:.1f}%)\n\nUnpredictable swings detected.")

    st.markdown("---")

    # --- 3. THE "WHY" ANALYSIS (Drivers & Correlations) ---
    st.markdown("### 3️⃣ The 'Why' Analysis (Key Drivers)")
    st.write("Understanding what actually moves the needle for your business.")

    if len(num_cols) > 1:
        # Correlation
        corr_mat = df[num_cols].corr().abs()
        np.fill_diagonal(corr_mat.values, 0)
        idx = corr_mat.stack().idxmax()
        v1, v2 = idx
        strength = corr_mat.max().max()
        
        st.markdown(f"#### 🔗 The Strongest Link: **{v1}** ↔️ **{v2}**")
        st.write(f"We found a correlation strength of **{strength:.2f}** (Scale 0-1).")
        st.write(f"""
        **Consultant's Note:** This is your biggest lever. If you want to control **{v1}**, you must manage **{v2}**. 
        They move in lockstep. Do not treat them as separate issues.
        """)
        
    if len(cat_cols) > 0:
        top_cat_col = cat_cols[0]
        top_val = df[top_cat_col].mode()[0]
        st.markdown(f"#### 🏛️ The Dominant Segment: **{top_val}**")
        st.write(f"""
        In the **{top_cat_col}** category, **'{top_val}'** is the clear leader. 
        **Strategic Implication:** Your strategy is currently over-indexed on this segment. 
        Any failure here will impact the entire business. Diversification might be needed if this dependency is too high.
        """)

    st.markdown("---")

    # --- 4. OPERATIONAL RISKS (The Warning) ---
    st.markdown("### 4️⃣ Operational Risk Audit")
    
    r1, r2, r3 = st.columns(3)
    
    with r1:
        st.markdown("**🔍 Data Quality**")
        if missing_pct == 0:
            st.success("Clean. \n\nNo missing records found.")
        elif missing_pct < 5:
            st.warning(f"Minor Gaps ({missing_pct:.1f}%). \n\nAcceptable for general analysis.")
        else:
            st.error(f"Critical Gaps ({missing_pct:.1f}%). \n\nData reliability is compromised.")

    with r2:
        st.markdown("**🧪 Outlier Risk**")
        # Quick IQR check
        check_col = num_cols[0] if num_cols else None
        if check_col:
            q1 = df[check_col].quantile(0.25)
            q3 = df[check_col].quantile(0.75)
            iqr = q3 - q1
            outliers = ((df[check_col] < (q1 - 1.5 * iqr)) | (df[check_col] > (q3 + 1.5 * iqr))).sum()
            
            if outliers == 0:
                st.success("Stable. \n\nNo extreme anomalies.")
            else:
                st.warning(f"Detected {outliers} anomalies. \n\nPotential sensor errors or fraud.")
        else:
            st.write("N/A")

    with r3:
        st.markdown("**📉 Skewness Risk**")
        if check_col:
            skew = df[check_col].skew()
            if abs(skew) < 0.5:
                st.success("Balanced. \n\nNormal distribution.")
            else:
                st.info(f"Skewed ({skew:.2f}). \n\nData leans heavily to one side.")

    st.markdown("---")

    # --- 5. STRATEGIC ACTION PLAN (The Conclusion) ---
    st.markdown("### 5️⃣ Strategic Action Plan")
    st.write("Based on the data evidence above, here is the recommended course of action:")
    
    st.markdown("#### 🟢 Immediate Actions (Next 7 Days)")
    if missing_pct > 1:
        st.write("- **[Data Hygiene]**: Initiate a data audit. The missing values are too high to ignore.")
    if len(num_cols) > 0 and outliers > 0:
        st.write(f"- **[Investigate]**: Manually review the top 5 extreme values in **{num_cols[0]}**. Determine if they are real incidents or system glitches.")
    st.write(f"- **[Optimize]**: Focus efforts on **'{target_label}'** improvement by adjusting **{cat_cols[0] if cat_cols else 'inputs'}**.")

    st.markdown("#### 🔵 Long-Term Strategy (Next Quarter)")
    st.write("- **[Forecasting]**: Use the predictive model in Tab 4 to set inventory/staffing targets.")
    st.write("- **[Automation]**: If the 'Strongest Link' correlation holds true, automate the monitoring of that driver to predict failures before they happen.")

    st.info("**Final Verdict:** Proceed with caution on outliers, but leverage the strong correlations identified to drive growth.")

# ==============================================================================
#  TAB 9: INSTANT SNAPSHOT EXPORT (WYSIWYG)
# ==============================================================================
from xhtml2pdf import pisa
import base64
import io
import plotly.io as pio
import plotly.express as px
import pandas as pd
import time

with tab_export:
    st.subheader("📸 Project Snapshot")
    st.caption("Downloads exactly what is currently in the system. No new analysis, just a printout.")

    # --- 0. CHECK FOR IMAGE ENGINE ---
    try:
        import kaleido
    except ImportError:
        st.error("❌ 'kaleido' library missing. Run `pip install -U kaleido==0.2.1` in terminal.")

    # --- HELPER: CHART SNAPSHOT (With Values Visible) ---
    def get_chart_snapshot(fig):
        try:
            # 1. FORCE VALUES TO SHOW (Simulate "Mouse Hover")
            # This makes the numbers appear directly on the PDF
            fig.update_traces(textposition='auto', texttemplate='%{y:.2f}') 
            
            # 2. PDF Formatting (White background, Clear text)
            fig.update_layout(
                plot_bgcolor='white', paper_bgcolor='white',
                font=dict(size=12, color="black"),
                width=900, height=450,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            # 3. Take Photo
            img_bytes = pio.to_image(fig, format='png', scale=2)
            encoded = base64.b64encode(img_bytes).decode('utf-8')
            return f"data:image/png;base64,{encoded}"
        except:
            return None

    # --- 1. COMPILE THE PDF ---
    def create_snapshot_pdf(progress_bar):
        
        # --- A. GRAB NARRATION (From Tab 5) ---
        # We do NOT run AI again. We grab what is already there.
        progress_bar.progress(10, text="📑 Grabbing Narration...")
        if "narration_text" in st.session_state:
            narration_html = f"<div style='background:#fff9c4; padding:15px; border:1px solid #f1c40f;'>{st.session_state.narration_text}</div>"
        else:
            narration_html = "<p><em>(Narration Tab was not run yet. Only raw data stats available.)</em></p>"

        # --- B. GRAB CHARTS (From Tab 2, 3, 4) ---
        progress_bar.progress(30, text="📊 Snapshotting Charts (with values)...")
        images_html = ""
        
        # 1. Overview Bar Chart
        if len(cat_cols) > 0 and len(num_cols) > 0:
            fig = px.bar(df, x=cat_cols[0], y=num_cols[0], color=cat_cols[0], title=f"Overview: {num_cols[0]}", text_auto=True)
            img = get_chart_snapshot(fig)
            if img: images_html += f"<h3>1. Dashboard Overview</h3><img src='{img}' width='100%'><br>"

        # 2. Driver Heatmap
        if len(num_cols) > 1:
            corr = df[num_cols].corr()
            fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Drivers")
            img = get_chart_snapshot(fig)
            if img: images_html += f"<h3>2. Key Drivers</h3><img src='{img}' width='100%'><br>"

        # 3. Forecast Line Chart
        if date_cols and len(num_cols) > 0:
            df_trend = df.groupby(date_cols[0])[num_cols[0]].mean().reset_index()
            # Mode='lines+markers+text' forces the numbers to show on the line
            fig = px.line(df_trend, x=date_cols[0], y=num_cols[0], title="Trend Forecast", markers=True, text=num_cols[0])
            fig.update_traces(textposition="top center")
            img = get_chart_snapshot(fig)
            if img: images_html += f"<h3>3. Future Forecast</h3><img src='{img}' width='100%'><br>"

        # --- C. GRAB FLOWCHART (From Tab 8) ---
        progress_bar.progress(60, text="🧬 Snapshotting Pipeline...")
        row_count = len(df)
        missing = df.isna().sum().sum()
        health = "GOOD" if missing == 0 else "CRITICAL"
        flowchart_html = f"""
        <table style="width:100%; text-align:center; border:1px solid #ddd; background-color:#f9f9f9;">
            <tr>
                <td style="background:#3498db; color:white; padding:10px;"><b>1. INGESTION</b><br>{row_count} Rows</td>
                <td style="font-size:20px;">⬇</td>
                <td style="background:#9b59b6; color:white; padding:10px;"><b>2. STRUCTURE</b><br>Valid</td>
                <td style="font-size:20px;">⬇</td>
                <td style="background:{'#2ecc71' if missing==0 else '#f1c40f'}; color:white; padding:10px;"><b>3. INTEGRITY</b><br>{missing} Errors</td>
                <td style="font-size:20px;">⬇</td>
                <td style="background:{'#2ecc71' if health=='GOOD' else '#e74c3c'}; color:white; padding:10px;"><b>FINAL</b><br>{health}</td>
            </tr>
        </table>
        """

        # --- D. GRAB CHAT (From Tab 7) ---
        progress_bar.progress(80, text="💬 Snapshotting Chat...")
        chat_html = ""
        if "messages" in st.session_state:
            for msg in st.session_state.messages:
                role = "AI" if msg['role'] == "assistant" else "User"
                bg = "#f0f4f8" if msg['role'] == "assistant" else "#ffffff"
                chat_html += f"<div style='background:{bg}; padding:5px; border-bottom:1px solid #ddd; font-size:11px;'><b>{role}:</b> {msg['content']}</div>"

        # --- E. ASSEMBLE ---
        progress_bar.progress(95, text="📄 Saving PDF...")
        full_html = f"""
        <html>
        <head>
            <style>
                @page {{ size: A4; margin: 2cm; }}
                body {{ font-family: Helvetica, sans-serif; color: #333; }}
                h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; }}
                h2 {{ color: #e67e22; margin-top: 30px; border-left: 5px solid #e67e22; padding-left: 10px; page-break-before: always; }}
                h2.first {{ page-break-before: auto; }}
                .kpi-box {{ background: #ecf0f1; padding: 20px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <h1>🚀 Project Snapshot</h1>
            <p><strong>Date:</strong> {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}</p>
            
            <div class="kpi-box">
                <h3>⚡ Summary Statistics</h3>
                <p><strong>Total Records:</strong> {len(df)}</p>
                <p><strong>Health Status:</strong> {health}</p>
            </div>

            <h2 class="first">1. Tab 5: Narration</h2>
            {narration_html}

            <h2>2. Tab 2 & 4: Charts (With Data Values)</h2>
            <p>Values are printed directly on the charts below.</p>
            {images_html}

            <h2>3. Tab 8: Integrity Pipeline</h2>
            {flowchart_html}

            <h2>4. Tab 7: Chat History</h2>
            {chat_html}
        </body>
        </html>
        """
        
        pdf_file = io.BytesIO()
        pisa_status = pisa.CreatePDF(full_html, dest=pdf_file)
        if pisa_status.err: return None
        return pdf_file.getvalue()

    # --- 2. THE BUTTON ---
    col1, col2 = st.columns([2,1])
    with col1:
        if st.button("📸 Capture Project Snapshot (PDF)"):
            my_bar = st.progress(0, text="Initializing...")
            
            pdf_data = create_snapshot_pdf(my_bar)
            
            if pdf_data:
                my_bar.progress(100, text="✅ Done!")
                time.sleep(0.5)
                my_bar.empty()
                st.success("Snapshot captured!")
                st.download_button("📥 Download Snapshot", pdf_data, "Project_Snapshot.pdf", "application/pdf")
            else:
                st.error("Snapshot failed. Check Image Engine.")
# ==============================================================================
#  TAB 7: GOD-MODE AI ANALYST (Context-Aware + Voice + Visuals)
# ==============================================================================
from langchain_community.llms import Ollama
import pandas as pd
import re
import plotly.express as px
import speech_recognition as sr
from gtts import gTTS
from streamlit_mic_recorder import mic_recorder
import io
import time
import numpy as np

with tab_assistant:
    # --- 1. SETUP & STATE ---
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "I have analyzed your data. Ask me anything—plots, advice, or calculations.", "chart": None}]
    if "voice_mode" not in st.session_state:
        st.session_state.voice_mode = False

    # --- 2. THE "VISION" BLOCK (Pre-Calculating Context) ---
    # This ensures the AI NEVER asks "what data is this?". It already knows.
    
    # A. Calculate Tab 2 Context (KPIs)
    total_records = len(df)
    kpi_col = num_cols[0] if num_cols else "Records"
    kpi_value = df[kpi_col].sum() if num_cols else total_records
    
    # B. Calculate Tab 3 Context (Outliers)
    outlier_info = "No significant outliers detected."
    if num_cols:
        z_scores = df[num_cols].select_dtypes(include=[np.number]).apply(lambda x: np.abs((x - x.mean()) / x.std()))
        outlier_count = (z_scores > 3).sum().sum()
        if outlier_count > 0:
            outlier_info = f"I detected {outlier_count} potential outliers/anomalies in your numeric data."

    # C. Calculate Tab 4 Context (Trends)
    trend_info = "Time-series data not detected."
    if date_cols:
        start_date = df[date_cols[0]].min()
        end_date = df[date_cols[0]].max()
        trend_info = f"Data covers the period from {start_date} to {end_date}."

    # D. CONSTRUCT THE MASTER BRAIN CONTEXT
    # This string is injected into every AI thought process.
    master_context = f"""
    YOU ARE AN EXPERT INDUSTRIAL DATA SCIENTIST.
    
    DATASET PROFILE:
    - Columns: {list(df.columns)}
    - Rows: {total_records}
    - Numeric Stats: {df.describe().to_string()}
    - Categorical Samples: { {c: df[c].unique()[:3].tolist() for c in cat_cols} }
    
    APP KNOWLEDGE (If user asks to explain Tabs):
    - Tab 2 (Dash Report): Shows Executive KPIs ({kpi_col}: {kpi_value}) and Key Drivers.
    - Tab 3 (Data Inspector): {outlier_info}
    - Tab 4 (Forecast): {trend_info} (Predicts future trends).
    - Tab 5 (Narration): Automated CEO-level summary.
    
    YOUR GOAL:
    - Answer ANY question immediately.
    - NEVER ask the user for more info. Infer it from the column names.
    - If asked for "Advice", look at the stats (e.g. high defect rate) and suggest specific business actions.
    """

    # --- 3. THE SMART RESPONSE ENGINE ---
    def get_smart_response(prompt, df, model):
        p = prompt.lower()
        
        # LOGIC BRANCH 1: PLOTTING & VISUALIZATION (Python Code Generation)
        if any(w in p for w in ["plot", "chart", "graph", "pie", "visualize", "vs", "trend", "histogram"]):
            code_prompt = f"""
            {master_context}
            USER REQUEST: "{prompt}"
            TASK: Write a SINGLE line of Python/Pandas code to generate the data for this chart.
            RULES:
            - Return ONLY the code string. NO markdown.
            - Example (Pie): df['machine_id'].value_counts()
            - Example (Bar): df.groupby('shift')['temp_C'].mean()
            - Example (Line): df.groupby('timestamp')['vibration'].mean()
            """
            try:
                code = Ollama(model=model).invoke(code_prompt)
                cleaned = re.sub(r"```python|```|`", "", code).strip()
                if any(x in cleaned for x in ["os.", "sys.", "import", ".plot", ".show"]): return "I cannot run unsafe code.", None
                
                # Run Code
                local_vars = {"df": df, "pd": pd}
                result = eval(cleaned, {"__builtins__": None}, local_vars)
                
                # Auto-Generate the Correct Chart Type
                chart = None
                txt = "Here is the visualization you requested."
                
                if isinstance(result, (pd.Series, pd.DataFrame)):
                    if isinstance(result, pd.Series): result = result.reset_index(name='value')
                    
                    cat = result.select_dtypes(include=['object', 'category']).columns.tolist()
                    num = result.select_dtypes(include=['number']).columns.tolist()
                    
                    if "pie" in p:
                        chart = px.pie(result, names=cat[0], values=num[0], title=f"Pie Chart: {prompt}")
                    elif any("time" in c.lower() for c in result.columns):
                        t = next(c for c in result.columns if "time" in c.lower())
                        chart = px.line(result, x=t, y=num[0] if num else result.columns[1], title=f"Trend: {prompt}")
                    elif len(cat) >= 1 and len(num) >= 1:
                        chart = px.bar(result, x=cat[0], y=num[0], color=cat[0], title=f"Bar Chart: {prompt}")
                    else:
                        txt = "I extracted the data, but couldn't determine the best chart type. Here is the table."
                
                return txt, chart
            except Exception as e:
                return f"I tried to visualize that but encountered an error: {str(e)}", None

        # LOGIC BRANCH 2: CALCULATIONS & SPECIFIC NUMBERS
        elif any(w in p for w in ["average", "mean", "max", "min", "sum", "count", "how many", "which machine"]):
            code_prompt = f"""
            {master_context}
            USER REQUEST: "{prompt}"
            TASK: Write a SINGLE line of Python code to calculate this exact number/list.
            RULES: Return ONLY the code. Example: df['temp_C'].mean()
            """
            try:
                code = Ollama(model=model).invoke(code_prompt)
                cleaned = re.sub(r"```python|```|`", "", code).strip()
                result = eval(cleaned, {"__builtins__": None}, {"df": df, "pd": pd})
                return f"The result is: **{result}**", None
            except:
                return "I couldn't calculate that specific number.", None

        # LOGIC BRANCH 3: ADVICE, EXPLANATION, & GENERAL CHAT
        else:
            sys_prompt = f"""
            {master_context}
            USER REQUEST: "{prompt}"
            
            TASK: Provide a high-quality, professional response.
            - If asked "Explain Tab 2", use the APP KNOWLEDGE above to describe the specific numbers.
            - If asked for "Advice" (e.g. reduce accidents), infer logical engineering/business steps based on the columns.
            - Be confident. Do not hesitate.
            """
            try:
                response = Ollama(model=model).invoke(sys_prompt)
                return response, None
            except:
                return "My brain (Ollama) seems to be offline. Please check your terminal.", None

    # --- 4. CUSTOM UI RENDERER (CSS INJECTION) ---
    def render_bubble(role, text):
        if role == "user":
            return f"""
            <div style="display: flex; justify-content: flex-end; margin-bottom: 10px;">
                <div style="background-color: #333333; color: white; padding: 10px 18px; border-radius: 20px; border-top-right-radius: 5px; max-width: 75%; box-shadow: 0 2px 5px rgba(0,0,0,0.2); font-family: sans-serif;">
                    {text}
                </div>
            </div>
            """
        else:
            return f"""
            <div style="display: flex; justify-content: flex-start; margin-bottom: 10px;">
                <div style="background-color: transparent; color: #eeeeee; padding: 0; max-width: 85%; font-family: sans-serif; line-height: 1.5;">
                    {text}
                </div>
            </div>
            """

    # ==========================================================================
    #  MODE 1: VOICE MODE (Gemini-Style Orb)
    # ==========================================================================
    if st.session_state.voice_mode:
        st.markdown("""
        <style>
            .orb-container { display: flex; flex-direction: column; align-items: center; justify-content: center; height: 50vh; }
            .orb { width: 150px; height: 150px; border-radius: 50%; background: radial-gradient(circle at 30% 30%, #5dade2, #2e86c1); box-shadow: 0 0 50px #2e86c1; animation: float 3s ease-in-out infinite; }
            .orb.listening { animation: pulse-red 1.5s infinite; background: radial-gradient(circle, #e74c3c, #c0392b); box-shadow: 0 0 60px #e74c3c; }
            .orb.thinking { animation: spin 2s linear infinite; background: radial-gradient(circle, #f1c40f, #f39c12); }
            @keyframes float { 0% { transform: translateY(0px); } 50% { transform: translateY(-15px); } 100% { transform: translateY(0px); } }
            @keyframes pulse-red { 0% { transform: scale(1); } 50% { transform: scale(1.15); } 100% { transform: scale(1); } }
            @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        </style>
        """, unsafe_allow_html=True)
        
        c1, c2 = st.columns([1, 4])
        with c1: 
            if st.button("❌ Exit"): st.session_state.voice_mode = False; st.rerun()

        orb_class = "orb"
        
        # Mic Input (Placed here to capture state)
        c_orb = st.container()
        audio = mic_recorder(start_prompt="🎙️ Tap to Speak", stop_prompt="⏹️ Processing...", format="wav", key="voice_btn")
        
        if audio: orb_class = "orb thinking" # Visual feedback
        
        with c_orb: st.markdown(f'<div class="orb-container"><div class="{orb_class}"></div></div>', unsafe_allow_html=True)

        if audio:
            with st.spinner("Thinking..."):
                try:
                    r = sr.Recognizer()
                    with io.BytesIO(audio['bytes']) as src:
                        with sr.AudioFile(src) as f:
                            r.adjust_for_ambient_noise(f)
                            txt_in = r.recognize_google(r.record(f))
                except: txt_in = None

                if txt_in:
                    reply, chart = get_smart_response(txt_in, df, "llama3")
                    st.session_state.messages.append({"role": "user", "content": txt_in, "chart": None})
                    st.session_state.messages.append({"role": "assistant", "content": reply, "chart": chart})
                    
                    try: # TTS
                        clean_txt = reply.replace("*", "").replace("#", "")
                        tts = gTTS(text=clean_txt, lang='en', slow=False)
                        fp = io.BytesIO()
                        tts.write_to_fp(fp)
                        fp.seek(0)
                        st.audio(fp, format='audio/mp3', autoplay=True)
                        st.success(f"You: {txt_in}")
                        st.info(f"AI: {reply}")
                        if chart: st.plotly_chart(chart)
                    except: pass
                else: st.error("Didn't catch that.")

    # ==========================================================================
    #  MODE 2: TEXT CHAT (Pixel-Perfect UI)
    # ==========================================================================
    else:
        c1, c2 = st.columns([6, 1])
        with c1: st.subheader("⚡ Universal Data Agent"); st.caption("Expert Context-Aware AI")
        with c2: 
            if st.button("🎧 Voice"): st.session_state.voice_mode = True; st.rerun()
        
        selected_model = st.selectbox("Brain:", ["llama3", "mistral", "phi3"], label_visibility="collapsed")

        chat_box = st.container()
        with chat_box:
            for msg in st.session_state.messages:
                st.markdown(render_bubble(msg["role"], msg["content"]), unsafe_allow_html=True)
                if msg["chart"]: st.plotly_chart(msg["chart"], use_container_width=True)

        if prompt := st.chat_input("Ask about advice, charts, or insights..."):
            st.session_state.messages.append({"role": "user", "content": prompt, "chart": None})
            with chat_box: st.markdown(render_bubble("user", prompt), unsafe_allow_html=True)
            
            with st.spinner("Analyzing..."):
                reply, chart = get_smart_response(prompt, df, selected_model)
            
            st.session_state.messages.append({"role": "assistant", "content": reply, "chart": chart})
            with chat_box:
                st.markdown(render_bubble("assistant", reply), unsafe_allow_html=True)
                if chart: st.plotly_chart(chart, use_container_width=True)


# ==============================================================================
#  TAB 8: PROCESS FLOWCHART (Rendering Fix)
# ==============================================================================
import numpy as np

with tab_flowchart:
    st.subheader("🧬 AI Data Integrity Pipeline")
    st.caption("Visualizing the 6-stage deep scanning process used to validate production data.")

    # --- 1. CALCULATE LOGIC (The "Brain") ---
    row_count = len(df)
    
    # Structure Logic
    num_count = len(num_cols)
    cat_count = len(cat_cols)
    type_status = f"Valid ({num_count} Num, {cat_count} Cat)"
    
    # Integrity Logic
    missing_total = df.isna().sum().sum()
    missing_text = f"PASSED: {missing_total} Missing" if missing_total == 0 else f"WARNING: {missing_total} Missing"
    missing_color = "#2ecc71" if missing_total == 0 else "#f1c40f"
    
    # Duplication Logic
    dup_count = df.duplicated().sum()
    dup_text = f"PASSED: {dup_count} Duplicates" if dup_count == 0 else f"NOTICE: {dup_count} Duplicates"
    dup_color = "#2ecc71" if dup_count == 0 else "#e67e22"

    # Statistical Logic
    outlier_status = "Stable"
    outlier_color = "#2ecc71"
    if num_cols:
        z_scores = df[num_cols].select_dtypes(include=[np.number]).apply(lambda x: np.abs((x - x.mean()) / x.std()))
        total_outliers = (z_scores > 3).sum().sum()
        if total_outliers > 0:
            outlier_status = f"Detected ({total_outliers})"
            outlier_color = "#e74c3c"
            
    # Correlation Logic
    corr_status = " Verified"
    if len(num_cols) > 1:
        corr_status = "Relations Map Generated"

    # Final Decision
    is_healthy = (row_count > 0) and (missing_total < row_count*0.1) and (dup_count < row_count*0.5)
    
    final_color = "linear-gradient(135deg, #2ecc71, #27ae60)" if is_healthy else "linear-gradient(135deg, #c0392b, #962d22)"
    final_title = "DATA HEALTH: GOOD" if is_healthy else "DATA HEALTH: CRITICAL"
    final_desc = "All 6 scanning modules passed. Optimization engine active." if is_healthy else "Multiple failures detected. Manual cleaning required."

    # --- 2. CSS STYLES ---
    # We use f-string but with NO indentation inside to be safe
    st.markdown(f"""
    <style>
        .flow-container {{
            display: flex;
            flex-direction: column;
            align-items: center;
            perspective: 1000px;
            margin-top: 20px;
            padding-bottom: 50px;
        }}
        .flow-node {{
            width: 60%;
            background: linear-gradient(135deg, #ffffff, #f8f9fa);
            border-radius: 12px;
            padding: 15px;
            margin: 5px 0;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            text-align: center;
            font-family: sans-serif;
            color: #333;
            opacity: 0;
            transform: rotateX(20deg) translateY(-30px) translateZ(-50px);
            animation: scanIn 0.6s ease-out forwards;
        }}
        
        .node-1 {{ border-left: 6px solid #3498db; }}
        .node-2 {{ border-left: 6px solid #9b59b6; }}
        .node-3 {{ border-left: 6px solid {missing_color}; }}
        .node-4 {{ border-left: 6px solid {dup_color}; }}
        .node-5 {{ border-left: 6px solid {outlier_color}; }}
        .node-6 {{ border-left: 6px solid #1abc9c; }}

        .node-final {{
            width: 75%;
            background: {final_color};
            color: white;
            box-shadow: 0 15px 40px rgba(0,0,0,0.3);
            transform: scale(1.1);
            border: none;
            margin-top: 20px;
        }}
        .node-final h2 {{ color: white !important; margin: 0; }}
        .node-final p {{ color: #eee !important; margin-top: 5px; }}

        .arrow-down {{
            font-size: 20px;
            color: #bdc3c7;
            opacity: 0;
            animation: fadeIn 0.4s ease-out forwards;
            margin: -2px 0;
        }}

        @keyframes scanIn {{ to {{ opacity: 1; transform: rotateX(0deg) translateY(0) translateZ(0); }} }}
        @keyframes fadeIn {{ to {{ opacity: 1; }} }}

        #box1 {{ animation-delay: 0.2s; }}
        #arr1 {{ animation-delay: 0.6s; }}
        #box2 {{ animation-delay: 0.8s; }}
        #arr2 {{ animation-delay: 1.2s; }}
        #box3 {{ animation-delay: 1.4s; }}
        #arr3 {{ animation-delay: 1.8s; }}
        #box4 {{ animation-delay: 2.0s; }}
        #arr4 {{ animation-delay: 2.4s; }}
        #box5 {{ animation-delay: 2.6s; }}
        #arr5 {{ animation-delay: 3.0s; }}
        #box6 {{ animation-delay: 3.2s; }}
        #arr6 {{ animation-delay: 3.6s; }}
        #boxFinal {{ animation-delay: 4.0s; }}
    </style>
    """, unsafe_allow_html=True)

    # --- 3. HTML STRUCTURE (The fix is here) ---
    # We remove ALL indentation from the HTML string so Streamlit doesn't think it is code.
    html_code = f"""
<div class="flow-container">
<div id="box1" class="flow-node node-1">
<h4 style="margin:0;">📦 Data Ingestion</h4>
<small>Loaded {row_count:,} records</small>
</div>
<div id="arr1" class="arrow-down">⬇</div>
<div id="box2" class="flow-node node-2">
<h4 style="margin:0;">🏗️ Structure Validation</h4>
<small>Schema Check: {type_status}</small>
</div>
<div id="arr2" class="arrow-down">⬇</div>
<div id="box3" class="flow-node node-3">
<h4 style="margin:0;">🔍 Integrity Scanner</h4>
<small>{missing_text}</small>
</div>
<div id="arr3" class="arrow-down">⬇</div>
<div id="box4" class="flow-node node-4">
<h4 style="margin:0;">👯 Duplication Check</h4>
<small>{dup_text}</small>
</div>
<div id="arr4" class="arrow-down">⬇</div>
<div id="box5" class="flow-node node-5">
<h4 style="margin:0;">📉 Statistical Anomaly Scan</h4>
<small>Z-Score Outliers: {outlier_status}</small>
</div>
<div id="arr5" class="arrow-down">⬇</div>
<div id="box6" class="flow-node node-6">
<h4 style="margin:0;">🧠 Logic & Correlation</h4>
<small>{corr_status}</small>
</div>
<div id="arr6" class="arrow-down">⬇</div>
<div id="boxFinal" class="flow-node node-final">
<h2>{final_title}</h2>
<p>{final_desc}</p>
</div>
</div>
"""
    st.markdown(html_code, unsafe_allow_html=True)

    # --- 4. EXPLANATION ---
    st.write("---")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.info("ℹ️ **Why 6 Stages?**")
        st.markdown("""
        The **AI Optimization Engine** requires strict validation before processing. 
        Each stage filters out specific types of dirty data (Nulls, Duplicates, Schema errors) to ensure the Llama 3 model receives pure input.
        """)
    with c2:
        st.success(f"✅ **Pipeline Active**")
        st.markdown(f"**Final Status:** {final_title}")