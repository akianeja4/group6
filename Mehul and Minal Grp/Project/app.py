import os
import streamlit as st
from tools2 import DataWorkspace
from brain import AutonomousAnalystAgent

st.set_page_config(page_title="Autonomous AI Data Analyst & ML Agent", layout="wide")
st.title("Autonomous AI Data Analyst & ML Agent")
if "workspace" not in st.session_state:
    st.session_state.workspace = DataWorkspace()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "file_payload" not in st.session_state:
    st.session_state.file_payload = None
if "active_filename" not in st.session_state:
    st.session_state.active_filename = None

with st.sidebar:
    st.header("1. API Configuration")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Free key from Google AI Studio.",
    )

    st.header("2. Upload Dataset / Document")
    uploaded_file = st.file_uploader(
        "Upload CSV, Excel, PDF, Image, or TXT",
        type=["csv", "xlsx", "xls", "pdf", "png", "jpg", "jpeg", "txt", "json"],
    )

    if st.session_state.workspace.df is not None:
        df = st.session_state.workspace.df
        st.success(f"Loaded `{st.session_state.active_filename}` ({df.shape[0]} rows × {df.shape[1]} cols)")

    if st.button("Reset Session"):
        st.session_state.workspace = DataWorkspace()
        st.session_state.messages = []
        st.session_state.file_payload = None
        st.session_state.active_filename = None
        st.rerun()

if not api_key:
    st.info("Enter your Gemini API key in the sidebar to activate the autonomous agent.")
    st.stop()

agent = AutonomousAnalystAgent(api_key=api_key, workspace=st.session_state.workspace)
if uploaded_file and uploaded_file.name != st.session_state.active_filename:
    with st.spinner(f"Agent is inspecting `{uploaded_file.name}`, running Python analytics, and training baseline ML"):
        try:
            payload = st.session_state.workspace.load_file(uploaded_file)
            if payload["file_path"]:
                payload["gemini_file"] = agent.upload_to_gemini(payload["file_path"])

            st.session_state.file_payload = payload
            st.session_state.active_filename = uploaded_file.name
            st.session_state.messages = []

            report_text, charts = agent.run_initial_autonomous_audit(payload)
            st.session_state.messages.append({
                "role": "assistant",
                "content": report_text,
                "charts": charts,
            })
        except Exception as e:
            st.error(f"Agent Error during initial audit: {e}")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for chart_path in msg.get("charts", []):
            if os.path.exists(chart_path):
                st.image(chart_path, use_container_width=True)
if prompt := st.chat_input("Ask the agent to plot trends, test hypotheses, or predict another target column..."):
    if not st.session_state.file_payload:
        st.warning("Upload a CSV, Excel, PDF, or image file in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt, "charts": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent reasoning & executing tools..."):
                try:
                    reply_text, charts = agent.ask_agent(
                        st.session_state.file_payload,
                        st.session_state.messages[:-1],
                        prompt,
                    )
                    st.markdown(reply_text)
                    for chart_path in charts:
                        if os.path.exists(chart_path):
                            st.image(chart_path, use_container_width=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": reply_text,
                        "charts": charts,
                    })
                except Exception as e:
                    st.error(f"Agent Execution Error: {e}")