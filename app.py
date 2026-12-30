"""
SmartLabel AI - Multimodal Ingredient & Health Risk Auditor
Upload an ingredient label photo for instant AI analysis.

Made by Abhishek Biswal
"""

import json
import os
import re

import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SmartLabel AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @keyframes fade-up {
        from { opacity: 0; transform: translateY(12px); }
    }
    @keyframes gradient-shift {
        50% { background-position: 100% 50%; }
    }
    @keyframes fill-bar {
        from { width: 0; }
    }

    p.main-header {
        font-size: 2.6rem !important;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.2rem;
        animation: fade-up 0.5s ease-out;
    }
    .main-header .title {
        background: linear-gradient(90deg, #1e3a5f, #2d6a4f, #52b788, #1e3a5f);
        background-size: 250% 100%;
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient-shift 10s ease-in-out infinite;
    }
    p.sub-header {
        color: #555;
        font-size: 1.1rem !important;
        animation: fade-up 0.7s ease-out;
    }

    /* Results ease into place */
    div[data-testid="stAlert"],
    div[data-testid="stMetric"],
    div[data-testid="stImage"],
    .st-key-ingredients {
        animation: fade-up 0.5s ease-out;
    }

    div[data-testid="stMetric"] {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 14px;
        border: 1px solid #e9ecef;
    }
    .risk-bar {
        height: 10px;
        border-radius: 5px;
        background: #e9ecef;
        overflow: hidden;
        margin-bottom: 0.5rem;
    }
    .risk-bar div {
        height: 100%;
        border-radius: 5px;
        animation: fill-bar 1s ease-out;
    }

    /* Gentle hover feedback */
    .stButton button,
    section[data-testid="stFileUploaderDropzone"] {
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(45, 106, 79, 0.25);
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #2d6a4f;
    }

    @media (prefers-reduced-motion: reduce) {
        p.main-header,
        .main-header .title,
        p.sub-header,
        div[data-testid="stAlert"],
        div[data-testid="stMetric"],
        div[data-testid="stImage"],
        .st-key-ingredients,
        .risk-bar div {
            animation: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ANALYSIS_PROMPT = """You are SmartLabel AI, an expert toxicologist, dermatologist, and nutritionist.
Analyze the uploaded product label image carefully.

Product category hint from user: {category}

Return ONLY valid JSON (no markdown fences) with this exact structure:
{{
  "product_name": "detected product name or 'Unknown Product'",
  "product_type": "food | snack | shampoo | skincare | cosmetic | other",
  "brand": "brand name or 'Unknown'",
  "ingredients": [
    {{
      "name": "ingredient name",
      "risk_level": "safe | low | medium | high",
      "is_allergen": true,
      "concern": "brief explanation of health/skin/dietary concern, or 'Generally recognized as safe'"
    }}
  ],
  "allergens_detected": ["list of common allergens found, e.g. peanuts, gluten, parabens"],
  "overall_risk_score": 1,
  "overall_risk_label": "Safe | Low Risk | Moderate Risk | High Risk",
  "summary": "2-3 sentence plain-English summary for a consumer",
  "recommendations": [
    "actionable recommendation 1",
    "actionable recommendation 2"
  ],
  "good_ingredients": ["beneficial ingredients if any"],
  "red_flags": ["specific concerning ingredients or claims"]
}}

Rules:
- Extract ALL visible ingredients from the label.
- For food: flag artificial colors, high sodium, trans fats, excessive sugar, allergens.
- For shampoo/skincare: flag sulfates, parabens, formaldehyde releasers, phthalates, harsh alcohols.
- is_allergen: true if the ingredient is, contains or is derived from a common allergen (e.g. peanuts, tree nuts, milk, egg, wheat/gluten, soy, fish, shellfish, sesame, or a known skin allergen), otherwise false.
- Never rate an allergen as "safe", and name the allergen in its concern.
- overall_risk_score: integer 1 (safest) to 10 (most concerning).
- If the image is blurry or not a label, set product_name to "Unable to read label" and explain in summary.
- Be accurate and educational, not alarmist.
"""

DISCLAIMER = (
    "AI-generated results can be incomplete or wrong. For education only, not medical or "
    "dietary advice. If you have an allergy or health condition, always check the label "
    "yourself and ask a qualified professional."
)

RISK_COLORS = {
    "safe": "#40916c",
    "low": "#52b788",
    "medium": "#e85d04",
    "high": "#c1121f",
}

RISK_EMOJI = {
    "safe": "✅",
    "low": "🟢",
    "medium": "🟠",
    "high": "🔴",
}


def get_api_key() -> str | None:
    """Resolve Gemini API key from Streamlit secrets or environment."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except (FileNotFoundError, KeyError):
        pass
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def parse_json_response(text: str) -> dict:
    """Extract JSON from model response, tolerating markdown fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def analyze_label(image_bytes: bytes, mime_type: str, category: str, api_key: str) -> dict:
    """Send label image to Gemini and return structured analysis."""
    client = genai.Client(api_key=api_key)

    # New Google accounts only have access to Gemini 3.x models.
    models_to_try = [
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]

    prompt = ANALYSIS_PROMPT.format(category=category)
    contents = [
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        prompt,
    ]

    last_error = None
    for model in models_to_try:
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            return parse_json_response(response.text)
        except Exception as exc:
            err = str(exc)
            last_error = exc
            # Skip unavailable models quickly; retry on temporary overload.
            if "503" in err or "UNAVAILABLE" in err or "high demand" in err.lower():
                continue
            if "404" in err or "NOT_FOUND" in err:
                continue
            raise

    raise RuntimeError(
        "All models failed (servers may be busy). Wait a minute and try again. "
        f"Last error: {last_error}"
    )


def score_color(score: object) -> str:
    """Name of the color for a 1-10 risk score; gray if the score is not a number."""
    if not isinstance(score, (int, float)):
        return "gray"
    if score <= 3:
        return "green"
    return "orange" if score <= 6 else "red"


def is_allergen(ingredient: dict, allergens: list[str]) -> bool:
    """True if the model flagged the ingredient or its name matches a detected allergen."""
    if ingredient.get("is_allergen") is True:
        return True
    name = ingredient.get("name", "").lower()
    # Compare singular forms so that "peanuts" also matches "peanut butter".
    return any(a.strip() and a.strip().lower().rstrip("s") in name for a in allergens)


def render_results(data: dict) -> None:
    """Render analysis results in a polished layout."""
    details, risk_score = st.columns([2, 1])
    with details:
        st.subheader(data.get("product_name", "Unknown Product"))
        st.markdown(f"**Brand:** {data.get('brand', '—')}")
        st.markdown(f"**Type:** {data.get('product_type', '—').title()}")
    with risk_score:
        score = data.get("overall_risk_score", "?")
        label = data.get("overall_risk_label", "Unknown")
        color = score_color(score)
        st.metric(
            "Risk Score", f"{score}/10", delta=label, delta_color=color, delta_arrow="off"
        )
        if color != "gray":
            fill = {"green": "#40916c", "orange": "#e85d04", "red": "#c1121f"}[color]
            width = max(0, min(score, 10)) * 10
            st.markdown(
                f'<div class="risk-bar"><div style="width:{width}%;background:{fill};"></div></div>',
                unsafe_allow_html=True,
            )

    st.warning(DISCLAIMER)

    st.markdown("---")
    st.subheader("📋 Executive Summary")
    st.info(data.get("summary", "No summary available."))

    ingredients = data.get("ingredients", [])
    allergens = data.get("allergens_detected", [])

    left, right = st.columns(2)

    with left, st.container(key="ingredients"):
        st.subheader("🧪 Ingredient Breakdown")
        if ingredients:
            for ing in ingredients:
                name = ing.get("name", "Unknown")
                risk = ing.get("risk_level", "low")
                concern = ing.get("concern", "")
                color = RISK_COLORS.get(risk.lower(), "#666")
                badge = f'{RISK_EMOJI.get(risk.lower(), "⚪")} {risk.upper()}'
                if is_allergen(ing, allergens):
                    # An allergen must never carry a reassuring green rating.
                    if risk.lower() in ("safe", "low"):
                        color = RISK_COLORS["high"]
                        badge = "⚠️ ALLERGEN"
                    else:
                        badge += " · ⚠️ ALLERGEN"
                st.markdown(
                    f"**{name}** &nbsp; "
                    f'<span style="color:{color};font-weight:600;">{badge}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(concern)
        else:
            st.warning("No ingredients could be extracted from the label.")

    with right:
        st.subheader("⚠️ Allergens & Red Flags")
        # Fall back to flagged ingredients so the two columns never disagree.
        listed = allergens or [
            ing.get("name", "Unknown") for ing in ingredients if is_allergen(ing, allergens)
        ]
        if listed:
            st.error("**Allergens detected:** " + ", ".join(listed))
        else:
            st.success("No common allergens detected.")

        red_flags = data.get("red_flags", [])
        if red_flags:
            for flag in red_flags:
                st.warning(f"🚩 {flag}")

        good = data.get("good_ingredients", [])
        if good:
            st.subheader("✨ Beneficial Ingredients")
            for g in good:
                st.success(f"✓ {g}")

    st.subheader("💡 Recommendations")
    for i, rec in enumerate(data.get("recommendations", []), 1):
        st.markdown(f"{i}. {rec}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/microscope.png",
        width=80,
    )
    st.title("SmartLabel AI")
    st.caption("Multimodal Ingredient & Health Risk Auditor")

    category = st.selectbox(
        "Product category",
        ["Auto-detect", "Food", "Snack", "Shampoo", "Skincare", "Cosmetic", "Other"],
        help="Helps the AI focus its analysis.",
    )

    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. Upload a clear photo of the ingredient label\n"
        "2. AI reads & extracts every ingredient\n"
        "3. Get instant health risk scores & advice"
    )

    api_key = get_api_key()
    if api_key:
        st.success("✅ API key configured")
    else:
        st.error("❌ No API key found")
        st.markdown(
            "Add your key in **Streamlit Secrets** or `.streamlit/secrets.toml`:\n"
            "```toml\nGEMINI_API_KEY = \"your-key-here\"\n```"
        )

    st.markdown("---")
    st.markdown("**Made by Abhishek Biswal**")
    st.caption("Powered by Google Gemini · Built with Streamlit")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
st.markdown('<p class="main-header">🔬 <span class="title">SmartLabel AI</span></p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload an ingredient label photo of any food, snack, '
    "shampoo, or skincare product for instant AI analysis.</p>",
    unsafe_allow_html=True,
)

st.caption(f"⚠️ {DISCLAIMER}")

uploaded = st.file_uploader(
    "📷 Upload label photo",
    type=["jpg", "jpeg", "png", "webp"],
    help="Take a well-lit, in-focus photo of the ingredients list on the package.",
)

if uploaded is not None:
    col_img, col_info = st.columns([1, 1.2])

    with col_img:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded label", width="stretch")

    with col_info:
        st.subheader("Ready to analyze")
        st.write(f"**File:** {uploaded.name}")
        st.write(f"**Size:** {uploaded.size / 1024:.1f} KB")
        st.write(f"**Category hint:** {category}")

        analyze_btn = st.button("🚀 Analyze Label", type="primary", width="stretch")

    if analyze_btn:
        if not api_key:
            st.error(
                "No Gemini API key configured. "
                "Get a free key at [Google AI Studio](https://aistudio.google.com/apikey) "
                "and add it to your secrets."
            )
            st.stop()

        with st.spinner("🔍 SmartLabel AI is reading your label…"):
            try:
                uploaded.seek(0)
                img_bytes = uploaded.read()

                ext = uploaded.name.rsplit(".", 1)[-1].lower()
                mime_map = {
                    "jpg": "image/jpeg",
                    "jpeg": "image/jpeg",
                    "png": "image/png",
                    "webp": "image/webp",
                }
                mime = mime_map.get(ext, "image/jpeg")

                result = analyze_label(img_bytes, mime, category, api_key)

                st.success("✅ Analysis complete!")
                render_results(result)

                with st.expander("📄 Raw JSON response"):
                    st.json(result)

            except json.JSONDecodeError:
                st.error("AI returned an invalid response. Please try again with a clearer photo.")
            except Exception as exc:
                err = str(exc)
                if "401" in err or "UNAUTHENTICATED" in err or "api key" in err.lower():
                    st.error(
                        "**Invalid API key.** Check your key in "
                        "[Google AI Studio](https://aistudio.google.com/apikey) "
                        "and add it to Streamlit Secrets as `GEMINI_API_KEY`."
                    )
                elif "503" in err or "UNAVAILABLE" in err or "high demand" in err.lower():
                    st.error("Gemini servers are busy right now. Wait 30 seconds and try again.")
                elif "429" in err or "quota" in err.lower():
                    st.error("API quota exceeded. Wait a few minutes and try again.")
                else:
                    st.error(f"Analysis failed: {err}")

else:
    st.markdown("---")
    st.subheader("📸 Tips for best results")
    tips_col1, tips_col2, tips_col3 = st.columns(3)
    with tips_col1:
        st.markdown("**Good lighting**\n\nAvoid shadows and glare on the label.")
    with tips_col2:
        st.markdown("**Fill the frame**\n\nCrop so the ingredient list fills most of the photo.")
    with tips_col3:
        st.markdown("**Stay in focus**\n\nHold steady; blurry text reduces accuracy.")

    st.markdown("---")
    st.subheader("🎯 What you'll get")
    demo_col1, demo_col2 = st.columns(2)
    with demo_col1:
        st.markdown(
            "- Full ingredient list extraction\n"
            "- Per-ingredient risk ratings\n"
            "- Allergen detection\n"
            "- Overall health risk score (1–10)"
        )
    with demo_col2:
        st.markdown(
            "- Red flag warnings\n"
            "- Beneficial ingredient highlights\n"
            "- Personalized recommendations\n"
            "- Works on food, snacks, shampoo & skincare"
        )
