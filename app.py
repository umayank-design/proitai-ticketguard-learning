
import streamlit as st
import pandas as pd
import plotly.express as px
from io import BytesIO
from learning_engine import TicketLearningEngine

st.set_page_config(page_title="PROITAI TicketGuard AI Learning Engine", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at top right, #123B70 0%, #07172F 42%, #030B18 100%); color:#EAF6FF;}
[data-testid="stMetric"] {background: rgba(255,255,255,0.06); border: 1px solid rgba(0,210,200,0.25); border-radius:18px; padding:16px;}
[data-testid="stMetricValue"] {color:#00D2C8; font-weight:900;}
.stButton button,.stDownloadButton button {background:linear-gradient(135deg,#00D2C8,#1DA1FF); color:#001325; border:none; border-radius:12px; font-weight:800;}
.logo {background:linear-gradient(135deg,#00D2C8,#1DA1FF); color:#001325; border-radius:18px; padding:12px 18px; font-weight:900; margin-right:12px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<span class="logo">TG</span><span style="font-size:34px;font-weight:900;">PROITAI™ TicketGuard</span>', unsafe_allow_html=True)
st.caption("AI Learning Engine V3 | Learns from historical ticket descriptions, resolutions and analyst corrections")

@st.cache_data(show_spinner=False)
def load_sample():
    return pd.read_excel("sample_ticket_dump.xlsx", header=2)

def read_upload(file):
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)
    for h in [0,1,2,3]:
        try:
            temp = pd.read_excel(file, header=h)
            if len(temp.columns) > 3:
                return temp
        except Exception:
            pass
    return pd.read_excel(file)

with st.sidebar:
    st.header("Learning Controls")
    uploaded = st.file_uploader("Upload historical ticket dump", type=["xlsx","csv"])
    use_sample = st.checkbox("Use included sample dump", value=True)
    st.info("For best results, add Correct Module and Correct RCA columns after analyst review.")

if uploaded:
    df = read_upload(uploaded)
elif use_sample:
    try:
        df = load_sample()
    except Exception:
        st.error("Sample file not found. Please upload a ticket dump.")
        st.stop()
else:
    st.info("Upload a ticket dump to start.")
    st.stop()

df = df.dropna(how="all").copy()

if "engine" not in st.session_state:
    st.session_state.engine = None
if "predicted" not in st.session_state:
    st.session_state.predicted = None
if "info" not in st.session_state:
    st.session_state.info = None

tabs = st.tabs(["Training Data", "Train Engine", "Predict Ticket", "Similar Tickets", "Learning Dashboard", "Export"])

with tabs[0]:
    st.subheader("Historical Training Data")
    st.write(f"Rows loaded: **{len(df):,}**")
    st.dataframe(df.head(100), use_container_width=True, height=420)

with tabs[1]:
    st.subheader("Train AI Learning Engine")
    st.write("This builds module classifier, RCA classifier and historical ticket similarity index.")
    if st.button("Train Engine"):
        with st.spinner("Training PROITAI learning engine..."):
            engine = TicketLearningEngine()
            info = engine.train(df)
            st.session_state.engine = engine
            st.session_state.info = info
            st.session_state.predicted = engine.predict_dataframe(df)
        st.success("Learning engine trained successfully.")
    if st.session_state.info:
        c1,c2,c3 = st.columns(3)
        c1.metric("Records Trained", f"{st.session_state.info['records_trained']:,}")
        c2.metric("Module Classes", len(st.session_state.info["module_classes"]))
        c3.metric("RCA Classes", len(st.session_state.info["rca_classes"]))
        st.write("Text columns used:", st.session_state.info["text_columns"])

with tabs[2]:
    st.subheader("Predict New Ticket")
    if st.session_state.engine is None:
        st.warning("Train the engine first.")
    else:
        text = st.text_area("Paste ticket description", "Unable to approve purchase order. Approval workflow is not moving to next approver.", height=150)
        if st.button("Predict"):
            res = st.session_state.engine.predict_one(text)
            a,b,c,d = st.columns(4)
            a.metric("Module", res["Predicted Module"])
            b.metric("Team", res["Recommended Team"])
            c.metric("RCA", res["Predicted RCA"])
            d.metric("Confidence", f"{res['Confidence %']}%")
            st.json(res)

with tabs[3]:
    st.subheader("Similar Historical Tickets")
    if st.session_state.engine is None:
        st.warning("Train the engine first.")
    else:
        text = st.text_area("Search similar historical issues", "Supplier site missing while creating purchase order.", height=120)
        if st.button("Find Similar"):
            sims = st.session_state.engine.similar_tickets(text, top_n=7)
            st.dataframe(sims, use_container_width=True, height=360)
            st.success("Use similar tickets to recommend previous fixes and reduce SME dependency.")

with tabs[4]:
    st.subheader("Learning Dashboard")
    if st.session_state.predicted is None:
        st.warning("Train the engine first.")
    else:
        p = st.session_state.predicted
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Tickets Analysed", f"{len(p):,}")
        c2.metric("Avg Confidence", f"{p['Confidence %'].mean():.1f}%")
        c3.metric("Auto Route", f"{(p['Routing Action'].eq('Auto-route to recommended team').mean()*100):.1f}%")
        c4.metric("Manual Review", int(p["Routing Action"].eq("Manual triage required").sum()))
        col1,col2 = st.columns(2)
        with col1:
            d = p["Predicted Module"].value_counts().reset_index()
            d.columns = ["Module","Tickets"]
            st.plotly_chart(px.bar(d, x="Module", y="Tickets", title="Learned Module Classification"), use_container_width=True)
        with col2:
            d = p["Predicted RCA"].value_counts().reset_index()
            d.columns = ["RCA","Tickets"]
            st.plotly_chart(px.pie(d, names="RCA", values="Tickets", title="Learned RCA Classification"), use_container_width=True)

with tabs[5]:
    st.subheader("Export Learned Output")
    if st.session_state.predicted is None:
        st.warning("Train the engine first.")
    else:
        buf = BytesIO()
        st.session_state.predicted.to_excel(buf, index=False)
        st.download_button("Download Learned Output", buf.getvalue(), "PROITAI_TicketGuard_AI_Learning_Output.xlsx")
