import os
from google import genai
from google.genai import types
from tools2 import DataWorkspace

MODEL_ID = "gemini-3.6-flash"

AGENT_SYSTEM_PROMPT = """
You are an Autonomous AI Data Analyst and Machine Learning Agent.
When given a tabular dataset (CSV/Excel), you have access to live Python execution (`run_analysis_and_plot`) and an automated Scikit-Learn pipeline (`train_baseline_ml_model`).

Follow this autonomous workflow:
1. NEVER guess calculations on tabular data—always call `run_analysis_and_plot` to verify numbers, group-by aggregations, outliers, or correlations.
2. When analyzing a dataset initially or answering trend/distribution questions, generate a clean, well-labeled Matplotlib chart (`plt.figure(figsize=(8, 4))`, clear title, axis labels) so the user gets visual evidence.
3. If the dataset has a clear target variable (e.g., Price, Churn, Sales, Outcome, Status, Target) or the user asks for predictions/drivers, autonomously call `train_baseline_ml_model` to evaluate predictive power and feature importances.
4. For PDFs, images, or text documents, analyze the uploaded document directly and extract structured insights with citations.
"""


class AutonomousAnalystAgent:
    def __init__(self, api_key: str, workspace: DataWorkspace):
        self.client = genai.Client(api_key=api_key)
        self.workspace = workspace

    def upload_to_gemini(self, file_path: str):
        try:
            return self.client.files.upload(file=file_path)
        finally:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)

    def _run_agent_turn(self, payload: dict, prompt: str) -> tuple[str, list[str]]:
        self.workspace.clear_turn_artifacts()
        if payload.get("gemini_file"):
            contents = [payload["gemini_file"], prompt]
            tools = []
        else:
            contents = [payload["text_context"], prompt]
            tools = self.workspace.get_agent_tools() if payload["type"] == "tabular" else []
        response = self.client.models.generate_content(
            model=MODEL_ID,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=AGENT_SYSTEM_PROMPT,
                tools=tools,
                temperature=0.2,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=6 
                ),
            ),
        )
        if response.text is None:
            raise RuntimeError("Gemini returned no text response.")
        return response.text, list(self.workspace.generated_charts)

    def run_initial_autonomous_audit(self, payload: dict) -> tuple[str, list[str]]:
        if payload["type"] == "tabular":
            audit_prompt = (
                "Perform an autonomous initial Data Science & ML audit on this dataset:\n"
                "1. Run Python analysis to verify key metrics, anomalies, and strongest correlations.\n"
                "2. Generate 1 informative Matplotlib chart highlighting the most important pattern in the data.\n"
                "3. Identify the best candidate target column for predictive modeling and run `train_baseline_ml_model` on it.\n"
                "4. Present a structured report covering: **Executive Highlights**, **Verified Data Insights**, **Baseline ML Model Results**, and **3 Suggested Next Analyses**."
            )
        else:
            audit_prompt = (
                "Analyze this document and provide:\n"
                "1. **Executive Summary**\n"
                "2. **Top 5 Key Highlights & Metrics**\n"
                "3. **Notable Risks, Trends, or Anomalies**\n"
                "4. **3 Suggested Follow-up Questions**"
            )
        return self._run_agent_turn(payload, audit_prompt)

    def ask_agent(self, payload: dict, chat_history: list, user_question: str) -> tuple[str, list[str]]:
        """Handles follow-up analytical, visualization, or ML modeling requests."""
        recent_context = "\n".join(
            [f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-4:]]
        )
        prompt = f"Conversation Context:\n{recent_context}\n\nUser Request: {user_question}"
        return self._run_agent_turn(payload, prompt)