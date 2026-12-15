
import altair as alt
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import base64

from PIL import Image, ImageOps
from streamlit_cropper import st_cropper
from retrieval_engine import RetrievalEngine
from pathlib import Path


st.set_page_config(
    page_title="FoodLens",
    page_icon=":material/restaurant:",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# BACKGROUND IMAGE

def set_background(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        return

    encoded = base64.b64encode(
        image_path.read_bytes()
    ).decode()

    mime_type = (
        "image/png"
        if image_path.suffix.lower() == ".png"
        else "image/jpeg"
    )

    st.markdown(f"""
    <style>

    [data-testid="stAppViewContainer"] {{
        background-image:
            linear-gradient(
                rgba(247, 248, 244, 0.9),
                rgba(247, 248, 244, 0.9)
            ),
            url("data:{mime_type};base64,{encoded}");

        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(12px);
        border-radius: 16px;
    }}

    </style>
    """, unsafe_allow_html=True)


ROOT = Path(__file__).resolve().parent

set_background(
    ROOT / "assets" / "Genshin.Impact.full.3828171.jpg"
)


# STYLING

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 5rem !important;
    padding-bottom: 2rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stVerticalBlock"] {
    gap: 0.85rem;
}

[data-testid="stMetric"] {
    padding: 12px 0;
}

[data-testid="stMetricValue"] {
    font-size: 30px;
    font-weight: 600;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed #a7b5a5;
    border-radius: 12px;
    padding: 18px;
}

.stButton > button {
    min-height: 44px;
    border-radius: 9px;
    font-weight: 500;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
}

.brand {
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.8px;
    color: #234b38;
}

.hero {
    font-size: clamp(32px, 4vw, 48px);
    font-weight: 700;
    letter-spacing: -2px;
    line-height: 1.15;
    margin-top: 24px;
    margin-bottom: 12px;
}

.description {
    color: #737d73;
    font-size: 15px;
    line-height: 1.7;
    max-width: 650px;
    margin-bottom: 20px;
}

.result-category {
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -1px;
    margin-bottom: 15px;
}

.calorie-value {
    font-size: 52px;
    font-weight: 700;
    letter-spacing: -3px;
    color: #234b38;
    line-height: 1.2;
}

.calorie-unit {
    font-size: 20px;
    font-weight: 400;
    letter-spacing: 0;
    color: #737d73;
}

.rank-label {
    font-size: 12px;
    font-weight: 500;
    color: #737d73;
}

hr {
    margin: 1.2rem 0 !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# RETRIEVAL ENGINE

@st.cache_resource(max_entries=2)
def load_engine(backbone, scenario):
    return RetrievalEngine(backbone=backbone, scenario=scenario)


def get_original_image(row):
    with Image.open(ROOT / row["image_path"]) as image:
        return image.convert("RGB")


def format_name(name):
    return name.replace("_", " ").title()


def image_preview(image, size=(600, 360)):
    preview = image.copy()

    preview.thumbnail(
        size,
        Image.Resampling.LANCZOS
    )

    return preview


def image_card(image, size=(320, 240)):
    return ImageOps.pad(
        image.convert("RGB"),
        size,
        method=Image.Resampling.LANCZOS,
        color="#edf0e9"
    )


def clear_results():
    for key in [
        "results",
        "calorie_info",
        "searched_image",
        "searched_backbone",
        "searched_scenario"
    ]:
        st.session_state.pop(key, None)


# NAVIGATION

nav1, nav2 = st.columns([2, 1])

with nav1:
    st.markdown(
        '<div class="brand">foodlens.</div>',
        unsafe_allow_html=True
    )

with nav2:
    page = st.segmented_control(
        "Navigation",
        ["Explore", "About"],
        default="Explore",
        label_visibility="collapsed"
    )

st.divider()


# ABOUT PAGE

if page == "About":
    st.title("About FoodLens")
    st.write(
        "FoodLens is a food image retrieval research prototype that uses "
        "visual similarity to display calorie information from reference foods."
    )
    st.subheader("Research methodology")
    st.write(
        "Original image or manual cropping → Pretrained CNN feature extraction → "
        "L2 normalization → Cosine similarity → Top-5 retrieval → "
        "Weighted reference calories"
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Highest Precision@1", "97.04%")
        st.caption("ResNet34 · Cropped")
    with col2:
        st.metric("Highest Precision@5", "95.48%")
        st.caption("MobileNetV2 · Cropped")
    with col3:
        st.metric("Highest MAP", "66.51%")
        st.caption("ResNet50 · Cropped")

    st.caption("Offline evaluation on 642 ECUSTFD query images and 2,228 database images.")
    evaluation = pd.DataFrame([
        ["ResNet50", "Original", 90.50, 88.68, 87.73, 86.17, 0.89, 2.60, 4.29, 8.36, 40.24],
        ["ResNet50", "Cropped", 95.33, 95.48, 94.77, 93.68, 0.92, 2.77, 4.59, 9.11, 66.51],
        ["ResNet34", "Original", 90.97, 90.76, 89.66, 87.13, 0.89, 2.65, 4.36, 8.45, 41.32],
        ["ResNet34", "Cropped", 97.04, 96.11, 95.33, 94.07, 0.93, 2.77, 4.60, 9.10, 65.96],
        ["MobileNetV2", "Original", 93.46, 92.58, 91.74, 90.03, 0.91, 2.71, 4.48, 8.76, 42.33],
        ["MobileNetV2", "Cropped", 96.57, 96.26, 95.48, 94.21, 0.93, 2.78, 4.61, 9.12, 65.56],
    ], columns=["Backbone", "Scenario", "P@1", "P@3", "P@5", "P@10", "R@1", "R@3", "R@5", "R@10", "MAP"])

    st.subheader("Retrieval performance")
    metric = st.selectbox("Evaluation metric", ["P@5", "MAP", "P@1", "P@3", "P@10", "R@1", "R@3", "R@5", "R@10"], key="about_metric")
    order = ["ResNet50", "ResNet34", "MobileNetV2"]
    scenarios = ["Original", "Cropped"]
    chart_data = evaluation[["Backbone", "Scenario", metric]].rename(
        columns={metric: "Score"}
    )
    upper = 100 if not metric.startswith("R@") else float(np.ceil(chart_data["Score"].max()))
    upper = upper * 1.12

    base = alt.Chart(chart_data).encode(
        x=alt.X("Backbone:N", sort=order, title=None,
                axis=alt.Axis(labelAngle=0, labelPadding=14, labelFontSize=13, ticks=False)),
        xOffset=alt.XOffset("Scenario:N", sort=scenarios,
                            scale=alt.Scale(paddingInner=0.18, paddingOuter=0.25)),
        y=alt.Y("Score:Q", title=f"{metric} (%)",
                scale=alt.Scale(domain=[0, upper], nice=False),
                axis=alt.Axis(grid=True, tickCount=5, labelFontSize=11)),
        color=alt.Color("Scenario:N", sort=scenarios,
                        scale=alt.Scale(domain=scenarios, range=["#A7B5A5", "#234B38"]),
                        legend=alt.Legend(title=None, orient="top", direction="horizontal",
                                          symbolType="square", labelFontSize=12)),
        tooltip=[alt.Tooltip("Backbone:N"), alt.Tooltip("Scenario:N"),
                 alt.Tooltip("Score:Q", title=f"{metric} (%)", format=".2f")]
    )
    bars = base.mark_bar(size=34, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
    labels = base.mark_text(dy=-9, fontSize=12, fontWeight="bold", color="#234B38").encode(
        text=alt.Text("Score:Q", format=".2f"), color=alt.value("#234B38")
    )
    chart = (bars + labels).properties(height=300, background="transparent").configure_view(
        stroke=None
    ).configure_axis(
        domain=False, gridColor="#D5DDD3", gridOpacity=0.65,
        labelColor="#526653", titleColor="#526653"
    ).configure_legend(labelColor="#526653")
    with st.container(border=True):
        st.altair_chart(chart, use_container_width=True, theme=None)
        st.caption("Original vs. Cropped · Values shown in percent")
    st.caption("All six scenarios use the same database and query split. MAP is calculated over the full ranking.")
    with st.expander("Complete evaluation results (%)", expanded=True):
        st.dataframe(evaluation, hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in evaluation.columns[2:]})
    st.write("Cropping improved aggregate retrieval metrics for all three backbones. "
             "MobileNetV2 achieved the highest Precision@5, while ResNet50 achieved the highest MAP. "
             "These results do not establish statistical significance or runtime superiority.")

    with st.expander("Technical configuration"):
        st.write("Dataset: ECUSTFD · 19 food categories")
        st.write("Database: 2,228 images · Query: 642 images")
        st.write("Input size: 224 × 224 · ImageNet normalization")
        st.write("Pretrained feature extraction without fine-tuning")
        st.table(pd.DataFrame({"Backbone": ["ResNet50", "ResNet34", "MobileNetV2"], "Feature dimension": [2048, 512, 1280]}))
        st.write("Similarity: Cosine similarity with L2-normalized features")
        st.write("Output: Top-5 original reference images")
        st.write("Calorie method: Top-5 similarity-weighted reference calories")

    with st.expander("Research limitations"):
        st.write("Calorie values are derived from retrieved reference foods, not measured directly from the uploaded image.")
        st.write("The system supports the 19 food categories available in ECUSTFD. External images may produce different results.")
        st.write("Offline cropping uses dataset bounding boxes, whereas the application uses manual cropping. Results may differ.")
        st.write("Cosine similarity is not a calibrated probability. Retrieval metrics measure category relevance, not calorie accuracy.")
    st.stop()


# CROP DIALOG

@st.dialog("Adjust your photo", width="large")
def crop_dialog():

    original = st.session_state["original_image"]

    preview = image_preview(
        original,
        size=(650, 400)
    )

    st.caption(
        "Drag the selection around the food. "
        "Remove unnecessary background where possible."
    )

    box = st_cropper(
        preview,
        realtime_update=True,
        box_color="#234b38",
        aspect_ratio=None,
        return_type="box",
        key=f"crop_{st.session_state['file_id']}"
    )

    scale_x = original.width / preview.width
    scale_y = original.height / preview.height

    left = max(
        0, int(box["left"] * scale_x)
    )

    top = max(
        0, int(box["top"] * scale_y)
    )

    right = min(
        original.width,
        int((box["left"] + box["width"]) * scale_x)
    )

    bottom = min(
        original.height,
        int((box["top"] + box["height"]) * scale_y)
    )

    valid_crop = right > left and bottom > top

    if valid_crop:

        cropped = original.crop(
            (left, top, right, bottom)
        )

        st.caption("Crop preview")

        st.image(
            image_preview(cropped, (320, 200)),
            width=250
        )

    else:
        st.warning("Select a valid crop area.")

    cancel, apply = st.columns(2)

    with cancel:

        if st.button(
            "Cancel",
            use_container_width=True
        ):
            st.rerun()

    with apply:

        if st.button(
            "Apply crop",
            type="primary",
            disabled=not valid_crop,
            use_container_width=True
        ):

            st.session_state["query_image"] = cropped
            st.session_state["is_cropped"] = True

            clear_results()

            st.rerun()


# FOOD DETAIL DIALOG

@st.dialog("Food reference")
def food_detail(row):

    try:
        image = get_original_image(row)

        st.image(
            image_preview(image),
            use_container_width=True
        )

    except Exception:
        st.warning("Reference image unavailable.")

    st.subheader(format_name(row["name"]))

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Energy",
            f"{row['calories']:.2f} kcal"
        )

        st.metric(
            "Reference weight",
            f"{row['weight_g']:.2f} g"
        )

    with col2:

        st.metric(
            "Energy per 100 g",
            f"{row['kcal_per_100g']:.2f} kcal"
        )

        st.metric(
            "Similarity",
            f"{row['similarity']:.4f}"
        )

    st.caption(
        "Nutritional information from the ECUSTFD dataset."
    )

    if st.button("Close", use_container_width=True):
        st.rerun()


# HERO SECTION

st.markdown(
    '<div class="hero">What’s on your plate?</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="description">
Upload a photo to find similar foods and explore
their calorie information.
</div>
""", unsafe_allow_html=True)


# MAIN WORKSPACE

left, right = st.columns(
    [1, 1],
    gap="large"
)


# UPLOAD AND IMAGE PREPARATION

with left:

    with st.container(border=True):

        st.markdown("**Your photo**")

        backbone = st.selectbox(
            "CNN Backbone",
            ["ResNet50", "ResNet34", "MobileNetV2"],
            index=2,
            key="selected_backbone",
            on_change=clear_results
        )

        feature_dimensions = {
            "ResNet50": 2048,
            "ResNet34": 512,
            "MobileNetV2": 1280
        }

        st.caption(
            f"Pretrained CNN · {feature_dimensions[backbone]} features"
        )

        uploaded = st.file_uploader(
            "Choose a food image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if uploaded is None:

            st.session_state.pop("file_id", None)
            st.session_state.pop("original_image", None)
            st.session_state.pop("query_image", None)
            st.session_state.pop("is_cropped", None)

            clear_results()

            st.info(
                "Choose a photo containing one food object."
            )

        else:

            file_id = hashlib.sha256(
                uploaded.getvalue()
            ).hexdigest()

            if st.session_state.get("file_id") != file_id:

                try:

                    original = ImageOps.exif_transpose(
                        Image.open(uploaded)
                    ).convert("RGB")

                except Exception:

                    st.error("Unable to open this image.")
                    st.stop()

                st.session_state["file_id"] = file_id

                st.session_state["original_image"] = (
                    original
                )

                st.session_state["query_image"] = (
                    original.copy()
                )

                st.session_state["is_cropped"] = False

                clear_results()

            query_image = st.session_state["query_image"]

            st.image(
                image_card(query_image, (640, 420)),
                use_container_width=True
            )

            status = (
                "Cropped image"
                if st.session_state["is_cropped"]
                else "Original image"
            )

            st.caption(
                f"{status} · "
                f"{query_image.width} × "
                f"{query_image.height} px"
            )

            crop_col, reset_col = st.columns(2)

            with crop_col:

                if st.button(
                    "Crop image",
                    icon=":material/crop:",
                    use_container_width=True
                ):

                    crop_dialog()

            with reset_col:

                if st.button(
                    "Reset",
                    icon=":material/refresh:",
                    use_container_width=True
                ):

                    st.session_state["query_image"] = (
                        st.session_state[
                            "original_image"
                        ].copy()
                    )

                    st.session_state["is_cropped"] = False

                    clear_results()

                    st.rerun()

            st.divider()

            if st.button(
                "Find similar foods",
                icon=":material/search:",
                type="primary",
                use_container_width=True
            ):

                clear_results()

                try:

                    with st.spinner(
                        "Finding similar foods..."
                    ):

                        scenario = (
                            "Cropped" if st.session_state["is_cropped"]
                            else "Original"
                        )
                        engine = load_engine(backbone, scenario)

                        results = engine.retrieve(
                            query_image,
                            k=5
                        )

                        calorie_info = (
                            engine.calculate_calories(
                                results
                            )
                        )

                        st.session_state["results"] = (
                            results
                        )

                        st.session_state["calorie_info"] = (
                            calorie_info
                        )

                        st.session_state["searched_image"] = (
                            query_image.copy()
                        )
                        st.session_state["searched_backbone"] = backbone
                        st.session_state["searched_scenario"] = scenario

                    st.toast(
                        "Found 5 similar foods",
                        icon=":material/check_circle:"
                    )

                except Exception as error:

                    clear_results()
                    st.error(f"Search failed: {error}")


# RESULT SUMMARY

with right:

    with st.container(border=True):

        st.markdown("**Your result**")

        if "results" not in st.session_state:

            st.markdown("""
            <div style="
                text-align:center;
                padding:80px 20px;
                color:#737d73;
            ">
                <h3 style="color:#526653;">
                    No results yet
                </h3>
                <p>
                    Your food matches and calorie
                    information will appear here.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            info = st.session_state["calorie_info"]

            results = st.session_state["results"]

            st.caption(
                f"Model: {st.session_state['searched_backbone']} · "
                f"{st.session_state['searched_scenario']}"
            )
            st.caption("Closest food category")

            st.markdown(
                format_name(info["category"])
            )

            st.divider()

            st.caption("Estimated energy")

            st.markdown(
                f"""
                <div class="calorie-value">
                    {info['weighted_calorie']:.2f}
                    <span class="calorie-unit">kcal</span>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Weighted average of 5 similar food references."
            )

            st.divider()

            st.write("**Average similarity**")

            st.progress(
                float(np.clip(
                    info["average_similarity"], 0, 1
                ))
            )

            st.caption(
                f"Cosine similarity: "
                f"{info['average_similarity']:.4f}"
            )

            st.write("**Reference calorie range**")

            st.write(
                f"{results['calories'].min():.2f} – "
                f"{results['calories'].max():.2f} kcal"
            )

            if results["name"].nunique() > 1:

                st.warning(
                    "Matches contain different food categories. "
                    "The calorie estimate may be less reliable."
                )

            st.caption(
                "This is a reference-based estimate, "
                "not a direct measurement of your food."
            )


# RETRIEVAL RESULTS

if "results" in st.session_state:

    results = st.session_state["results"]

    info = st.session_state["calorie_info"]

    st.divider()

    title_col, count_col = st.columns([4, 1])

    with title_col:
        st.subheader("Similar foods")
        st.caption(
            f"{st.session_state['searched_backbone']} · "
            f"{st.session_state['searched_scenario']}"
        )

    with count_col:
        st.caption(f"{len(results)} matches found")

    sort_by = st.selectbox(
        "Sort results",
        [
            "Most similar",
            "Lowest calories",
            "Highest calories"
        ]
    )

    display_results = results.copy()

    if sort_by == "Lowest calories":

        display_results = display_results.sort_values(
            "calories",
            ascending=True
        )

    elif sort_by == "Highest calories":

        display_results = display_results.sort_values(
            "calories",
            ascending=False
        )

    else:

        display_results = display_results.sort_values(
            "rank"
        )

    columns = st.columns(5, gap="small")

    for i, (_, row) in enumerate(
        display_results.iterrows()
    ):

        with columns[i]:

            with st.container(border=True):

                rank = int(row["rank"])

                st.caption(
                    "Best match" if rank == 1
                    else f"Match {rank:02d}"
                )

                try:

                    result_image = (
                        get_original_image(row)
                    )

                    st.image(
                        image_card(result_image),
                        use_container_width=True
                    )

                except Exception:

                    st.warning("Image unavailable")

                st.markdown(
                    f"**{format_name(row['name'])}**"
                )

                st.markdown(
                    f"### {row['calories']:.1f} kcal"
                )

                st.caption(
                    f"{row['weight_g']:.1f} g reference"
                )

                st.progress(
                    float(np.clip(
                        row["similarity"], 0, 1
                    ))
                )

                st.caption(
                    f"Similarity {row['similarity']:.4f}"
                )

                if st.button(
                    "View details",
                    key=f"detail_{rank}",
                    use_container_width=True
                ):

                    food_detail(row)


    # ADDITIONAL INFORMATION

    st.divider()

    with st.expander("Calorie calculation"):

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Top-1",
                f"{info['top1_calorie']:.2f} kcal"
            )

        with col2:

            st.metric(
                "Top-5 Mean",
                f"{info['mean_calorie']:.2f} kcal"
            )

        with col3:

            st.metric(
                "Top-5 Weighted",
                f"{info['weighted_calorie']:.2f} kcal"
            )

        st.caption(
            "The main estimate uses cosine similarity "
            "as the weight for each retrieved calorie value."
        )


    with st.expander("Detailed retrieval data"):

        table = results[[
            "rank",
            "name",
            "weight_g",
            "kcal_per_100g",
            "calories",
            "similarity"
        ]].copy()

        table.columns = [
            "Rank",
            "Food",
            "Weight (g)",
            "kcal / 100g",
            "Calories",
            "Similarity"
        ]

        st.dataframe(
            table.round(4),
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Export results",
            data=table.to_csv(index=False).encode("utf-8"),
            file_name="foodlens_results.csv",
            mime="text/csv",
            icon=":material/download:"
        )


# FOOTER

st.divider()

st.caption(
    "FoodLens · Food image retrieval research project"
)
