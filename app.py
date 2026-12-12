import json

import joblib
import streamlit as st

import train
from src.model import METRICS_PATH, MODEL_PATH, MODEL_VERSION, predict_output

st.set_page_config(page_title="Power Plant Output", page_icon="⚡", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff;
      background:linear-gradient(135deg,#1d4ed8,#38bdf8)}
.card .big{font-size:3rem;font-weight:700;line-height:1.1}
.card .sub{opacity:.93}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)

FIELDS = {
    "temperature": ("Air temperature (°C)", "Outdoor air temperature at the plant.", 0.1, "%.1f"),
    "exhaust_vacuum": ("Exhaust vacuum (cm Hg)", "Vacuum at the steam turbine exhaust.", 0.1, "%.1f"),
    "pressure": ("Air pressure (millibar)", "Outdoor atmospheric pressure.", 0.1, "%.1f"),
    "humidity": ("Relative humidity (%)", "Outdoor relative humidity.", 0.1, "%.1f"),
}


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about two minutes)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_metrics():
    return json.loads(METRICS_PATH.read_text())


model, info = get_model(), get_metrics()
stats = info["feature_stats"]

st.title("⚡ Power Plant Output")
st.write("Enter the conditions at a combined-cycle power plant and get the expected net "
         "electrical output for that hour.")

values = {}
with st.form("form"):
    cols = st.columns(2)
    for i, (key, (label, hint, step, fmt)) in enumerate(FIELDS.items()):
        values[key] = cols[i % 2].number_input(
            label, min_value=0.0, max_value=float(stats[key]["max"]) * 1.5,
            value=round(stats[key]["median"], 1), step=step, format=fmt, help=hint)
    go = st.form_submit_button("Estimate output", type="primary")

if go:
    out = [FIELDS[k][0].split(" (")[0].lower() for k, v in values.items()
           if not stats[k]["min"] <= v <= stats[k]["max"]]
    if out:
        st.warning("These values are outside the range the model has seen (" + ", ".join(out)
                   + "), so the estimate is less reliable.")
    pred = predict_output(model, **values)
    diff = pred - info["mean_output"]
    mae = info["test"]["mae"]
    st.markdown(
        f'<div class="card"><div class="sub">Expected net output</div>'
        f'<div class="big">{pred:,.1f} MW</div>'
        f'<div class="sub">Typically within ±{mae:.1f} MW · '
        f'{abs(diff):.0f} MW {"above" if diff >= 0 else "below"} the plant average '
        f'({info["mean_output"]:.0f} MW)</div></div>', unsafe_allow_html=True)
    st.markdown('<p class="note">An estimate from six years of hourly readings at one plant '
                'running at full load.</p>', unsafe_allow_html=True)
