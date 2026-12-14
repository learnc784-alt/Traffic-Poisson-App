import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import poisson, expon, chisquare

st.set_page_config(page_title="Poisson Traffic Engineering Analyzer", layout="wide")

st.title("🚦 Poisson Distribution in Traffic Engineering")
st.markdown("Real-World Traffic Flow, Signal Overflow & Pedestrian Safety Simulator")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Traffic Parameters")
lam = st.sidebar.slider("Average Arrival Rate λ (vehicles/min)", min_value=0.5, max_value=30.0, value=4.0, step=0.5)
t = st.sidebar.slider("Observation Interval t (minutes)", min_value=0.5, max_value=10.0, value=1.0, step=0.5)
k_target = st.sidebar.number_input("Target Vehicle Count (k)", min_value=0, max_value=100, value=6)
lane_capacity = st.sidebar.number_input("Signal Lane Queue Capacity (vehicles)", min_value=1, max_value=100, value=8)

st.sidebar.header("2. Pedestrian Crossing Parameters")
crossing_time = st.sidebar.slider("Required Safe Crossing Time (seconds)", min_value=2.0, max_value=20.0, value=5.0, step=0.5)

mu = lam * t  # Expected arrivals (lambda * t)

# --- TABS FOR EACH PPT MODULE ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Vehicle Arrival & Queue Overflow",
    "🚶 Pedestrian Crossing Safety",
    "⏱️ Vehicle Headway (Exponential)",
    "📁 Real-World CSV Data Validator"
])

# === TAB 1: VEHICLE ARRIVAL & SIGNAL PLANNING ===
with tab1:
    st.subheader("Vehicle Arrival Probability & Signal Queue Risk")
    
    prob_exact = poisson.pmf(k_target, mu)
    prob_less_eq = poisson.cdf(k_target, mu)
    prob_overflow = 1 - poisson.cdf(lane_capacity, mu)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Expected Arrivals (λ·t)", f"{mu:.2f} veh")
    col2.metric(f"Exact P(X = {k_target})", f"{prob_exact*100:.2f}%")
    col3.metric(f"At Most P(X ≤ {k_target})", f"{prob_less_eq*100:.2f}%")
    col4.metric(f"Queue Overflow P(X > {lane_capacity})", f"{prob_overflow*100:.2f}%",
                delta="High Risk" if prob_overflow > 0.15 else "Safe",
                delta_color="inverse")

    # Plot PMF
    max_k = max(int(mu * 2.5), k_target + 4, lane_capacity + 3)
    k_vals = np.arange(0, max_k + 1)
    pmf_vals = poisson.pmf(k_vals, mu)

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ['#ff4b4b' if k > lane_capacity else ('#ffa500' if k == k_target else '#4da6ff') for k in k_vals]
    ax.bar(k_vals, pmf_vals, color=colors, edgecolor='black', alpha=0.85)
    ax.axvline(mu, color='green', linestyle='--', linewidth=1.5, label=f'Mean (λt = {mu:.1f})')
    ax.set_title(f"Poisson Probability Distribution (λ = {lam} veh/min, t = {t} min)")
    ax.set_xlabel("Number of Vehicles Arriving (k)")
    ax.set_ylabel("Probability P(X = k)")
    ax.legend()
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    st.pyplot(fig)

    st.info("Color Legend: **Orange** = Target k | **Red** = Exceeds Lane Capacity (Queue Spillback) | **Blue** = Within Capacity")

# === TAB 2: PEDESTRIAN CROSSING GAPS ===
with tab2:
    st.subheader("Uncontrolled Road Pedestrian Gap Analysis")
    lam_sec = lam / 60.0
    prob_safe_gap = np.exp(-lam_sec * crossing_time)
    expected_gaps_per_min = lam * prob_safe_gap

    c1, c2 = st.columns(2)
    c1.metric(f"Probability of Safe {crossing_time}s Gap P(X=0)", f"{prob_safe_gap*100:.2f}%")
    c2.metric("Expected Safe Crossing Windows / Min", f"{expected_gaps_per_min:.2f} gaps/min")

    if prob_safe_gap < 0.20:
        st.error("⚠️ **Engineering Recommendation:** Safe gap probability is below 20%. Install a pedestrian signal or zebra crossing with speed breakers.")
    elif prob_safe_gap < 0.50:
        st.warning("⚡ **Engineering Recommendation:** Moderate traffic delay for pedestrians. Consider a pedestrian refuge island.")
    else:
        st.success("✅ **Engineering Recommendation:** Sufficient natural gaps exist for safe uncontrolled pedestrian crossing.")

# === TAB 3: HEADWAY ANALYSIS ===
with tab3:
    st.subheader("Time Headway Distribution (Negative Exponential)")
    st.markdown("When arrivals follow a Poisson process, time gaps between consecutive vehicles follow an Exponential distribution.")
    
    mean_headway = 60.0 / lam if lam > 0 else 0
    st.write(f"**Average Time Headway (1/λ):** `{mean_headway:.2f} seconds` between vehicles")

    t_sec = np.linspace(0, max(30, mean_headway * 4), 200)
    pdf_headway = lam_sec * np.exp(-lam_sec * t_sec)

    fig2, ax2 = plt.subplots(figsize=(8, 3.5))
    ax2.plot(t_sec, pdf_headway, color='purple', linewidth=2)
    ax2.fill_between(t_sec, pdf_headway, where=(t_sec >= crossing_time), color='green', alpha=0.3, label=f'Safe Gaps ≥ {crossing_time}s')
    ax2.set_title("Negative Exponential Headway Distribution")
    ax2.set_xlabel("Time Headway Between Vehicles (seconds)")
    ax2.set_ylabel("Probability Density")
    ax2.legend()
    ax2.grid(True, linestyle=':', alpha=0.6)
    st.pyplot(fig2)

# === TAB 4: REAL-WORLD CSV VALIDATOR ===
with tab4:
    st.subheader("Test Real-World Traffic Count Data Against Poisson Assumptions")
    st.markdown("Upload a CSV file with a column named **`vehicle_count`** (e.g., vehicles counted per 1-minute interval), or test with sample road data.")

    uploaded_file = st.file_uploader("Upload Traffic CSV", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        counts = df['vehicle_count'].dropna().astype(int).values
    else:
        st.caption("Using sample 30-minute road observation data:")
        counts = np.array([3, 5, 4, 2, 6, 4, 3, 5, 4, 7, 2, 3, 4, 5, 3, 4, 6, 3, 4, 2, 5, 4, 3, 4, 5, 3, 4, 2, 6, 4])

    obs_mean = np.mean(counts)
    obs_var = np.var(counts, ddof=1)
    vmr = obs_var / obs_mean if obs_mean > 0 else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Observed Mean (λ)", f"{obs_mean:.2f}")
    m2.metric("Observed Variance (σ²)", f"{obs_var:.2f}")
    m3.metric("Variance-to-Mean Ratio (VMR)", f"{vmr:.2f}")

    # Compare Observed vs Theoretical Poisson
    unique_k, obs_freq = np.unique(counts, return_counts=True)
    k_range = np.arange(0, max(unique_k) + 2)
    obs_aligned = [obs_freq[list(unique_k).index(k)] if k in unique_k else 0 for k in k_range]
    exp_aligned = poisson.pmf(k_range, obs_mean) * len(counts)

    fig3, ax3 = plt.subplots(figsize=(8, 3.5))
    ax3.bar(k_range - 0.15, obs_aligned, width=0.3, label="Observed Counts (Real Data)", color="steelblue")
    ax3.bar(k_range + 0.15, exp_aligned, width=0.3, label="Theoretical Poisson", color="coral")
    ax3.set_xlabel("Vehicles per Interval (k)")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Observed Traffic vs. Theoretical Poisson Fit")
    ax3.legend()
    st.pyplot(fig3)

    if 0.7 <= vmr <= 1.3:
        st.success("✅ **Assumption Check Passed:** Variance ≈ Mean (VMR ≈ 1). Traffic is free-flowing and random—Poisson model is valid!")
    elif vmr > 1.3:
        st.warning("⚠️ **Overdispersion Detected (VMR > 1.3):** Traffic arrivals are bunched/platooned (e.g., near a traffic signal or peak congestion). Simple Poisson underestimates extreme queues.")
    else:
        st.info("ℹ️ **Underdispersion Detected (VMR < 0.7):** Vehicle arrivals are unusually uniform/regulated (consider Erlang distribution).")