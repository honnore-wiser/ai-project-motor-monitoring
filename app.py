"""
GENAI801 Proof-of-Concept Dashboard: Smart Motor Condition Monitoring
--------------------------------------------------------------------
Displays sequential ESP32 sensor readings (temperature in °C and vibration
trigger count), ML predictions (STABLE vs. DISTURBED) loaded from a saved
scikit-learn pipeline, temperature/vibration trends, and reading history.
Supports automatic 3-second refreshes via `@st.fragment(run_every=3)`.

Safety & Scope Note:
- Low-voltage tabletop proof-of-concept only; do not connect to mains power.
- Classroom demonstration model; not a certified fault detector.
"""

from pathlib import Path
import joblib
import mysql.connector
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "",
    "database": "motor_monitoring",
}

DEFAULT_MODEL_PATH = Path("best_motor_condition_pipeline.joblib")
DEFAULT_CSV_FALLBACK = Path("motor_dataset_500.csv")
AUTO_REFRESH_SECONDS = 3

DISCLAIMER_TEXT = (
    "Classroom proof-of-concept model only — not a certified fault detector. "
    "Built for low-voltage tabletop demonstration and educational evaluation."
)


# ---------------------------------------------------------------------------
# Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_ml_pipeline(model_file: str):
    """Load and cache the trained scikit-learn preprocessing + classifier pipeline."""
    path = Path(model_file)
    if not path.exists():
        return None
    return joblib.load(path)


def fetch_mysql_readings(session_filter: str | None = None, limit: int = 200) -> pd.DataFrame:
    """Query sequential readings from MySQL `motor_monitoring.readings`."""
    conn = mysql.connector.connect(**DB_CONFIG)
    try:
        query = """
            SELECT
                id,
                session_id,
                seq_num,
                recorded_at_utc,
                temp_c,
                vib_count,
                is_valid,
                predicted_condition
            FROM readings
        """
        params: list = []
        if session_filter and session_filter != "All Sessions":
            query += " WHERE session_id = %s"
            params.append(session_filter)
        query += " ORDER BY id DESC LIMIT %s"
        params.append(int(limit))

        df = pd.read_sql(query, conn, params=params)
        if not df.empty:
            df = df.sort_values("id", ascending=True).reset_index(drop=True)
        return df
    finally:
        conn.close()


def get_available_sessions() -> list[str]:
    """Retrieve distinct session IDs from MySQL for sidebar filtering."""
    conn = mysql.connector.connect(**DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT session_id FROM readings ORDER BY session_id ASC")
        sessions = [row[0] for row in cursor.fetchall() if row[0]]
        cursor.close()
        return sessions
    finally:
        conn.close()


def load_csv_fallback(csv_path: Path, limit: int = 200) -> pd.DataFrame:
    """Load readings from a CSV fallback if MySQL is offline during a demo."""
    if not csv_path.exists():
        return pd.DataFrame(
            columns=[
                "session_id",
                "seq_num",
                "recorded_at_utc",
                "temp_c",
                "vib_count",
                "is_valid",
                "predicted_condition",
            ]
        )
    df = pd.read_csv(csv_path).rename(
        columns={"Temperature_C": "temp_c", "Vibration_Count": "vib_count"}
    )
    if "session_id" not in df.columns:
        df["session_id"] = "CSV_SESSION"
    if "seq_num" not in df.columns:
        df["seq_num"] = range(1, len(df) + 1)
    if "recorded_at_utc" not in df.columns:
        df["recorded_at_utc"] = ""
    if "is_valid" not in df.columns:
        df["is_valid"] = 1
    return df.tail(limit).reset_index(drop=True)


def attach_predictions(df: pd.DataFrame, model) -> pd.DataFrame:
    """Ensure every row has a `predicted_condition` label using the loaded pipeline."""
    if df.empty:
        return df
    out = df.copy()
    out["temp_c"] = pd.to_numeric(out["temp_c"], errors="coerce")
    out["vib_count"] = pd.to_numeric(out["vib_count"], errors="coerce")

    if model is not None:
        preds = model.predict(out[["temp_c", "vib_count"]])
        out["predicted_condition"] = [str(p) for p in preds]
    elif "predicted_condition" not in out.columns:
        out["predicted_condition"] = "UNAVAILABLE"
    return out


# ---------------------------------------------------------------------------
# Auto-Refreshing Live Monitoring Fragment
# ---------------------------------------------------------------------------
def _make_live_fragment(refresh_interval: int | None):
    @st.fragment(run_every=refresh_interval)
    def render_live_panel(
        data_source: str,
        selected_session: str,
        history_limit: int,
        model,
    ) -> None:
        df = pd.DataFrame()
        if data_source == "MySQL (motor_monitoring)":
            try:
                df = fetch_mysql_readings(session_filter=selected_session, limit=history_limit)
            except Exception as exc:
                st.error(f"MySQL connection failed on port 3306: {exc}")
                st.info("Tip: Verify XAMPP MySQL is running or switch to 'CSV Fallback' in the sidebar.")
                df = load_csv_fallback(DEFAULT_CSV_FALLBACK, limit=history_limit)
        else:
            df = load_csv_fallback(DEFAULT_CSV_FALLBACK, limit=history_limit)

        df = attach_predictions(df, model)

        if df.empty:
            st.info("No sensor readings found yet. Run your serial + MySQL logger script to record readings.")
            return

        # Top KPI Row
        latest = df.iloc[-1]
        prev_temp = df.iloc[-2]["temp_c"] if len(df) >= 2 else latest["temp_c"]
        temp_delta = (
            round(float(latest["temp_c"]) - float(prev_temp), 2)
            if pd.notna(latest["temp_c"]) and pd.notna(prev_temp)
            else None
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Predicted Condition", str(latest["predicted_condition"]))
        col2.metric(
            "Latest Temperature (°C)",
            "NaN" if pd.isna(latest["temp_c"]) else f"{float(latest['temp_c']):.2f} °C",
            delta=f"{temp_delta:+.2f} °C" if temp_delta is not None else None,
        )
        col3.metric(
            "Latest Vibration Triggers",
            "N/A" if pd.isna(latest["vib_count"]) else f"{int(latest['vib_count'])}",
        )
        col4.metric("Displayed Rows", f"{len(df)} (Session: {selected_session})")

        st.divider()

        # Trend Charts Section
        chart_left, chart_right = st.columns(2)
        chart_df = df.reset_index(drop=True).copy()
        chart_df["Window"] = chart_df.index + 1

        with chart_left:
            st.subheader("Temperature Trend (°C)")
            st.line_chart(
                data=chart_df,
                x="Window",
                y="temp_c",
                x_label="Sequential Window",
                y_label="Temperature (°C)",
            )

        with chart_right:
            st.subheader("Vibration Trigger Count Trend")
            st.line_chart(
                data=chart_df,
                x="Window",
                y="vib_count",
                x_label="Sequential Window",
                y_label="Vibration Triggers",
            )

        # Sequential Reading History Table
        st.subheader("Sequential Reading History & Predictions")
        display_cols = [
            c
            for c in [
                "session_id",
                "seq_num",
                "recorded_at_utc",
                "temp_c",
                "vib_count",
                "is_valid",
                "predicted_condition",
            ]
            if c in df.columns
        ]
        st.dataframe(df[display_cols].iloc[::-1].reset_index(drop=True), width="stretch")

    return render_live_panel


# ---------------------------------------------------------------------------
# Main Dashboard UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Smart Motor Condition Monitoring | GENAI801",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("⚙️ Smart Motor Condition Monitoring Dashboard")
    st.caption(
        "GENAI801 Proof-of-Concept • ESP32 Serial + XAMPP MySQL (Port 3306) + scikit-learn Pipeline"
    )
    st.warning(DISCLAIMER_TEXT)

    # Sidebar Controls
    st.sidebar.header("Data & Model Controls")
    auto_refresh = st.sidebar.toggle(
        f"Auto-Refresh Every {AUTO_REFRESH_SECONDS}s",
        value=True,
        help="Automatically queries new readings and updates predictions every 3 seconds.",
    )
    data_source = st.sidebar.radio(
        "Data Source",
        options=["MySQL (motor_monitoring)", "CSV Fallback"],
        index=0,
    )
    history_limit = st.sidebar.slider(
        "Sequential Rows to Display", min_value=10, max_value=300, value=50, step=10
    )
    model_path_str = st.sidebar.text_input("Saved Pipeline Path", value=str(DEFAULT_MODEL_PATH))

    model = load_ml_pipeline(model_path_str)
    if model is None:
        st.sidebar.error(f"Pipeline not found at `{model_path_str}`.")

    selected_session = "All Sessions"
    if data_source == "MySQL (motor_monitoring)":
        try:
            sessions = ["All Sessions"] + get_available_sessions()
            selected_session = st.sidebar.selectbox("Filter by Session", options=sessions)
        except Exception:
            selected_session = "All Sessions"

    if st.sidebar.button("Refresh Now"):
        st.rerun()

    interval = AUTO_REFRESH_SECONDS if auto_refresh else None
    live_panel = _make_live_fragment(interval)
    live_panel(data_source, selected_session, history_limit, model)


if __name__ == "__main__":
    main()