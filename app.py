import os
import pandas as pd
import numpy as np
import gradio as gr
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px

# -----------------------------
# CONFIG
# -----------------------------
REQUIRED_COLUMNS = [
    "Channel",
    "Region",
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]

FEATURE_COLUMNS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]

DATA_PATH = "R_Dataset.csv"

# -----------------------------
# LOAD + VALIDATE
# -----------------------------
def load_data():
    try:
        if not os.path.exists(DATA_PATH):
            return None, "R_Dataset.csv not found in repo."
        df = pd.read_csv(DATA_PATH)
        return df, None
    except Exception as e:
        return None, str(e)


def validate_data(df):
    try:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            return None, f"Missing columns: {missing}"

        df = df.copy().dropna()

        if df.empty:
            return None, "Dataset empty after removing NA."

        return df, None
    except Exception as e:
        return None, str(e)


# -----------------------------
# PREPROCESS
# -----------------------------
def preprocess_data(df):
    try:
        scaler = StandardScaler()
        X = scaler.fit_transform(df[FEATURE_COLUMNS])
        return X, None
    except Exception as e:
        return None, str(e)


# -----------------------------
# KMEANS
# -----------------------------
def run_kmeans(df, X, k):
    try:
        model = df.copy()
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        model["Cluster"] = km.fit_predict(X)
        return model, km, None
    except Exception as e:
        return None, None, str(e)


# -----------------------------
# DIAGNOSTICS
# -----------------------------
def create_diagnostics(df):
    try:
        X, err = preprocess_data(df)
        if err:
            return None, None, err

        wcss, sil = [], []
        ks = list(range(2, 11))

        for k in ks:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X)
            wcss.append(km.inertia_)
            sil.append(silhouette_score(X, labels))

        fig1 = px.line(x=ks, y=wcss, labels={"x": "K", "y": "WCSS"}, title="Elbow Method")
        fig2 = px.line(x=ks, y=sil, labels={"x": "K", "y": "Silhouette"}, title="Silhouette Score")

        return fig1, fig2, None
    except Exception as e:
        return None, None, str(e)


# -----------------------------
# 3D PLOT
# -----------------------------
def create_3d_plot(df):
    try:
        cols = ["Grocery", "Detergents_Paper", "Milk"]

        df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")

        fig = px.scatter_3d(
            df,
            x="Grocery",
            y="Detergents_Paper",
            z="Milk",
            color="Cluster",
            symbol="Channel",
            title="3D Customer Segmentation",
        )

        return fig, None
    except Exception as e:
        return None, str(e)


# -----------------------------
# CLUSTER PROFILES
# -----------------------------
def create_cluster_profiles(df):
    try:
        sizes = df.groupby("Cluster").size().reset_index(name="Count")

        means = df.groupby("Cluster")[FEATURE_COLUMNS].mean().astype(float)

        channel = df.groupby(["Cluster", "Channel"]).size().reset_index(name="Count")
        region = df.groupby(["Cluster", "Region"]).size().reset_index(name="Count")

        fig_sizes = px.bar(sizes, x="Cluster", y="Count", title="Cluster Sizes")

        fig_means = px.imshow(
            means,
            aspect="auto",
            title="Cluster Means Heatmap",
            color_continuous_scale="Viridis"
        )

        fig_channel = px.bar(channel, x="Cluster", y="Count", color="Channel", title="Channel Distribution")

        fig_region = px.bar(region, x="Cluster", y="Count", color="Region", title="Region Distribution")

        return fig_sizes, fig_means, fig_channel, fig_region, None
    except Exception as e:
        return None, None, None, None, str(e)


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def init_all(k):
    df, err = load_data()
    if err:
        return None, None, None, None, None, None, None, err

    df, err = validate_data(df)
    if err:
        return None, None, None, None, None, None, None, err

    fig_elbow, fig_sil, err = create_diagnostics(df)
    if err:
        return None, None, None, None, None, None, None, err

    X, err = preprocess_data(df)
    if err:
        return None, None, None, None, None, None, None, err

    df_model, _, err = run_kmeans(df, X, k)
    if err:
        return None, None, None, None, None, None, None, err

    fig_3d, err = create_3d_plot(df_model)
    if err:
        return None, None, None, None, None, None, None, err

    fig_sizes, fig_means, fig_channel, fig_region, err = create_cluster_profiles(df_model)
    if err:
        return None, None, None, None, None, None, None, err

    return (
        fig_elbow,
        fig_sil,
        fig_3d,
        fig_sizes,
        fig_means,
        fig_channel,
        fig_region,
        ""
    )


# -----------------------------
# UI
# -----------------------------
with gr.Blocks(title="Recheio Customer Segmentation") as app:

    gr.Markdown("# Recheio Customer Segmentation")

    k_slider = gr.Slider(2, 10, value=4, step=1, label="Select number of segments")

    with gr.Tabs():

        with gr.Tab("Diagnostics"):
            elbow_plot = gr.Plot()
            sil_plot = gr.Plot()

        with gr.Tab("3D View"):
            plot_3d = gr.Plot()

        with gr.Tab("Profiling"):
            sizes_plot = gr.Plot()
            means_plot = gr.Plot()
            channel_plot = gr.Plot()
            region_plot = gr.Plot()

        with gr.Tab("Errors"):
            error_box = gr.Textbox(label="System Messages", interactive=False)

    app.load(
        fn=init_all,
        inputs=k_slider,
        outputs=[
            elbow_plot,
            sil_plot,
            plot_3d,
            sizes_plot,
            means_plot,
            channel_plot,
            region_plot,
            error_box
        ],
    )

    k_slider.change(
        fn=init_all,
        inputs=k_slider,
        outputs=[
            elbow_plot,
            sil_plot,
            plot_3d,
            sizes_plot,
            means_plot,
            channel_plot,
            region_plot,
            error_box
        ],
    )

import os

if "SPACE_ID" in os.environ:
    app.launch(server_name="0.0.0.0", server_port=7860)
else:
    app.launch()