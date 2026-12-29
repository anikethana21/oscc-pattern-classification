"""
pages/About.py — About Page for OralPath AI (opens in a new tab/window)
"""
import base64
import sys
import textwrap
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="About — OralPath AI",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
REPO_ROOT = ROOT_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CSS_PATH = ROOT_DIR / "styles.css"
BG_PATH = ROOT_DIR / "hero1_bg.png"

css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
bg_css = ""
if BG_PATH.exists():
    ext = BG_PATH.suffix.lower().lstrip(".")
    mime = "png" if ext == "png" else "jpeg"
    b64_bg = base64.b64encode(BG_PATH.read_bytes()).decode("utf-8")
    bg_css = f"""
    .stApp {{
        background-image: url("data:image/{mime};base64,{b64_bg}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        background-repeat: no-repeat;
    }}
    """

about_css = """
.block-container {
    max-width: 820px !important;
    padding-top: 5.5rem !important;
    padding-bottom: 3rem !important;
}

.op-about-card h2 {
    color: #0f172a;
    font-size: 1.35rem;
    font-weight: 700;
    margin: 1.6rem 0 0.5rem 0;
    border-bottom: 1px solid rgba(15, 23, 42, 0.12);
    padding-bottom: 0.35rem;
}

.op-about-card h2:first-child {
    margin-top: 0;
}

.op-about-card p,
.op-about-card li {
    color: #1e293b;
    font-size: 0.98rem;
    line-height: 1.6;
}

.op-about-card ul,
.op-about-card ol {
    margin: 0.4rem 0 0.9rem 1.35rem;
}

.op-notice-box {
    margin-top: 1.25rem;
    padding: 1rem 1.15rem;
    background: rgba(254, 243, 199, 0.78);
    border-left: 4px solid #d97706;
    border-radius: 8px;
}

.op-notice-box h2 {
    border-bottom: none !important;
    margin: 0 0 0.3rem 0 !important;
    padding-bottom: 0 !important;
    color: #92400e !important;
    font-size: 1.15rem !important;
}

.op-notice-box p {
    margin: 0 !important;
    color: #78350f !important;
}
"""

st.markdown(f"<style>{css}\n{bg_css}\n{about_css}</style>", unsafe_allow_html=True)

st.markdown(
    textwrap.dedent(
        """
        <div class="op-navbar">
            <div class="op-brand">OralPath AI</div>
            <div class="op-nav-links">
                <a href="/" target="_self">HOME</a>
                <a href="/About" target="_self">ABOUT</a>
                <a href="/Contact" target="_blank" rel="noopener noreferrer">CONTACT</a>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

about_html = textwrap.dedent(
    """
    <div class="op-page-card op-about-card">
    <section>
    <h2>What the Product Does</h2>
    <p>
    You upload a whole slide image, and the platform divides it into small
    tiles and analyses each one with a deep learning model that looks at
    both wider tissue context and finer cellular detail. Each tile is
    placed in one of seven categories:
    </p>
    <ul>
    <li>Cohesive</li>
    <li>Non-cohesive</li>
    <li>Dispersive</li>
    <li>Epithelial dysplasia</li>
    <li>Normal</li>
    <li>No feature</li>
    <li>Blank</li>
    </ul>
    </section>

    <section>
    <h2>How It Works</h2>
    <ol>
    <li><strong>Upload</strong> a de-identified whole slide image.</li>
    <li><strong>Analyse:</strong> the slide is tiled and processed by our model.</li>
    <li><strong>Review</strong> the tile predictions and slide-level summary.</li>
    <li><strong>Confirm:</strong> a qualified pathologist makes the final assessment.</li>
    </ol>
    </section>

    <section>
    <h2>Uses</h2>
    <ul>
    <li><strong>Review support:</strong> draw attention to areas that may need a closer look.</li>
    <li><strong>Research:</strong> study the distribution of tissue patterns across slides.</li>
    <li><strong>Education:</strong> help students explore oral histopathology.</li>
    </ul>
    </section>

    <section>
    <h2>Who We Are</h2>
    <p>
    We are Computer Science and Engineering students at M S Ramaiah
    University of Applied Sciences, Bengaluru: Akshay G B, Amrutha S G,
    Anikethana Reddy J L and Durgesh B. The project is guided by
    Dr. Divya B S and co-guided by Dr. Roopa S Rao.
    </p>
    </section>

    <section class="op-notice-box">
    <h2>Important Notice</h2>
    <p>
    OSCC Insight is a research prototype. It has not been clinically
    validated or approved as a medical device. It does not provide a
    diagnosis, cancer stage or prognosis, and must not replace the
    judgement of a qualified medical professional.
    </p>
    </section>
    </div>
    """
)

st.markdown(about_html, unsafe_allow_html=True)