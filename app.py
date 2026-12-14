"""Streamlit dashboard. Run: streamlit run app.py"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from analysis import load_clean, experiment, FEATURES, NUM, NAMES, TARGET, SOURCE

st.set_page_config(page_title="Heart Attack Analysis | DMV 2026",page_icon="❤️",layout="wide")
st.markdown("""
<style>
.block-container{padding-top:2rem;max-width:1220px}
[data-testid=stMetric]{background:#f2f7f7;border:1px solid #c9dddd;border-radius:10px;padding:14px}
[data-testid=stMetricLabel]{color:#24545d}
</style>
""", unsafe_allow_html=True)
@st.cache_data
def get_data():
    return load_clean()
@st.cache_resource
def get_results():
    df,_=get_data()
    return experiment(df)
df,audit=get_data();result=get_results();metrics=result['metrics']
st.title("Heart Attack Analysis")
st.caption("Data Mining and Visualization • ITS • 2026")
st.warning("Academic benchmark only. The dataset's binary label is not a validated forecast of a future heart attack. Do not use this dashboard for personal diagnosis or treatment.")
with st.sidebar:
    st.header("Explore the study")
    page=st.radio("Page",["Overview","Exploratory analysis","Model evaluation","Classification demo"],label_visibility="collapsed")
    st.divider()
    st.markdown("[Approved Kaggle dataset]("+SOURCE+")")
    st.caption("Logistic Regression and Random Forest · reproducible seed 42")
if page=="Overview":
    a,b,c,d=st.columns(4)
    a.metric("Clean records",len(df));b.metric("Features",len(FEATURES));c.metric("Class 1",int(df.output.sum()));d.metric("Exact duplicates removed",audit['duplicate_rows'])
    left,right=st.columns(2)
    with left:
        st.subheader("Dataset class distribution")
        st.bar_chart(df.output.value_counts().sort_index().rename(index={0:'Class 0',1:'Class 1'}),color="#257A83")
    with right:
        st.subheader("Cleaning audit")
        st.dataframe(pd.DataFrame([["Original rows",audit["raw_rows"]],["Missing cells",audit["raw_missing_cells"]],["Removed duplicates",audit["duplicate_rows"]],["Clean rows",audit["clean_rows"]]],columns=["Check","Value"]),hide_index=True,use_container_width=True)
        st.write("The target is output (0 or 1). The original codes are preserved to avoid assigning unsupported meanings.")
    st.subheader("Cleaned dataset")
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.download_button("Download clean CSV",df.to_csv(index=False),"heart_clean.csv","text/csv")
elif page=="Exploratory analysis":
    lo,hi=st.slider("Age range (years)",int(df.age.min()),int(df.age.max()),(int(df.age.min()),int(df.age.max())))
    classes=st.multiselect("Dataset labels",options=[0,1],default=[0,1])
    sub=df[df.age.between(lo,hi)&df.output.isin(classes)]
    st.metric("Filtered records",len(sub))
    if sub.empty: st.info("No records match these filters.")
    else:
        feature=st.selectbox("Numerical variable",NUM,format_func=lambda x:NAMES[x])
        bins=st.slider("Histogram bins",5,30,12)
        hist=pd.crosstab(pd.cut(sub[feature],bins=bins,duplicates='drop').astype(str),sub.output)
        hist=hist.rename(columns={0:'Class 0',1:'Class 1'})
        st.bar_chart(hist)
        left,right=st.columns(2)
        with left:
            st.subheader("Group mean")
            st.bar_chart(sub.groupby('output')[feature].mean().rename(index={0:'Class 0',1:'Class 1'}))
        with right:
            st.subheader("Summary statistics")
            st.dataframe(sub[NUM].describe().T.round(2),use_container_width=True)
        st.subheader("Numeric correlation matrix")
        st.dataframe(sub[NUM+[TARGET]].corr().style.background_gradient(cmap="coolwarm",vmin=-1,vmax=1).format("{:.2f}"),use_container_width=True)
elif page=="Model evaluation":
    st.subheader("Held-out evaluation")
    st.caption(f"Both models use the same stratified split: {result['train_n']} training records and {result['test_n']} independent test records. Five-fold CV is run on training only.")
    st.dataframe(metrics[['Model','Accuracy','Precision','Recall','F1','ROC_AUC','CV_AUC_mean','CV_AUC_sd']].style.format({c:"{:.3f}" for c in metrics.columns if c not in ('Model','TN','FP','FN','TP')}),hide_index=True,use_container_width=True)
    st.bar_chart(metrics.set_index('Model')[['Accuracy','Precision','Recall','F1','ROC_AUC']].T)
    chosen=st.selectbox("Inspect model",list(result['models']))
    a,b=st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(result['cms'][chosen],index=['Actual 0','Actual 1'],columns=['Predicted 0','Predicted 1']),use_container_width=True)
        row=metrics.set_index('Model').loc[chosen]
        st.write(f"False positives: {row.FP:.0f} · False negatives: {row.FN:.0f}")
    with b:
        st.subheader("ROC curve")
        curve=pd.DataFrame(result['curves'][chosen]); st.line_chart(curve,x='fpr',y='tpr')
    st.subheader("Training-only feature selection")
    features=pd.DataFrame(result['selected'][chosen]).sort_values('F_score',ascending=False)
    st.bar_chart(features.set_index('feature')['F_score'])
    st.caption("ANOVA F scores describe association, not cause. Categorical variables are one-hot encoded.")
    st.download_button("Download metrics CSV",metrics.to_csv(index=False),"model_metrics.csv","text/csv")
else:
    st.subheader("Explore an existing holdout record")
    st.write("Select a de-identified dataset row not used to train the models. Compare the two predictions with its recorded class.")
    pred=result['predictions']
    idx=st.selectbox("Holdout row index",pred.row_index.tolist(),format_func=lambda x:f"Record {x} (zero-based cleaned index)")
    row=pred[pred.row_index==idx].iloc[0]; record=df.loc[[idx],FEATURES]
    st.dataframe(record.rename(columns=NAMES),hide_index=True,use_container_width=True)
    st.metric("Recorded dataset label",int(row.actual))
    a,b=st.columns(2)
    for col,name in zip([a,b],result['models']):
        with col:
            st.subheader(name);st.metric("Predicted dataset class",int(row[name+'_class']))
            st.write(f"Model score for class 1: {row[name+'_score']:.3f}")
            st.progress(float(row[name+'_score']))
            st.caption("Matches recorded class" if row[name+'_class']==row.actual else "Does not match recorded class")
    st.info("The class score is not calibrated personal risk. No personal health information is requested or stored.")
