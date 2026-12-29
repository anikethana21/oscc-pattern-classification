import base64
import os
import sys
import smtplib
from email.message import EmailMessage
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Contact — OralPath AI",
    page_icon="✉️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ROOT_DIR = Path(__file__).resolve().parent.parent
CSS_PATH = ROOT_DIR / "styles.css"
BG_PATH = BASE_DIR / "hero1_bg.png"

# Load shared CSS + original-color background image + Contact-page overrides
css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
bg_css = ""
if BG_PATH.exists():
    b64_bg = base64.b64encode(BG_PATH.read_bytes()).decode("utf-8")
    bg_css = f"""
    .stApp {{
        background-image: url("data:image/jpeg;base64,{b64_bg}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    """

contact_css = """
/* Compact, centered Contact Us card */
.block-container {
    max-width: 560px !important;
    padding-top: 3rem !important;
    padding-bottom: 3rem !important;
}

/* Remove extra inner border around st.form */
[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

/* Dark, crisp field labels */
[data-testid="stTextInput"] label,
[data-testid="stTextInput"] label p,
[data-testid="stTextArea"] label,
[data-testid="stTextArea"] label p {
    color: #0f172a !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
}

/* Light frosted text inputs & nested BaseWeb textarea wrapper */
[data-testid="stTextInput"] > div > div,
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="textarea"] > div,
[data-testid="stTextArea"] > div,
[data-testid="stTextArea"] > div > div {
    background-color: rgba(255, 255, 255, 0.85) !important;
    border-color: rgba(15, 23, 42, 0.16) !important;
    border-radius: 10px !important;
}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: transparent !important;
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    caret-color: #0f172a !important;
    font-size: 0.95rem !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
}

/* Change focus border to cyan-blue (removes default red) */
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
[data-testid="stTextInput"] > div > div:focus-within,
[data-testid="stTextArea"] > div > div:focus-within {
    border-color: #0284c7 !important;
    box-shadow: 0 0 0 2px rgba(2, 132, 199, 0.20) !important;
}

/* Fix the "Press Ctrl+Enter to submit form" helper text color */
[data-testid="InputInstructions"] {
    color: #475569 !important;
}

/* Cyan-blue gradient SEND button (replaces default red) */
[data-testid="stFormSubmitButton"] > button {
    width: 100% !important;
    background: linear-gradient(90deg, #0284c7 0%, #06b6d4 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 1.25rem !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.06em !important;
    margin-top: 0.5rem !important;
    box-shadow: 0 4px 14px rgba(2, 132, 199, 0.28) !important;
}

[data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.06);
}
"""

st.markdown(f"<style>{css}\n{bg_css}\n{contact_css}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# DEFAULT EMAIL & SMTP CONFIGURATION
# Set these in .streamlit/secrets.toml or environment variables (recommended)
# ------------------------------------------------------------------------------
def get_config(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


DEFAULT_TO_EMAIL = get_config("CONTACT_TO_EMAIL", "your-email@example.com")
SMTP_SERVER = get_config("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(get_config("SMTP_PORT", "587"))
SMTP_USER = get_config("SMTP_USER", DEFAULT_TO_EMAIL)
SMTP_PASSWORD = get_config("SMTP_PASSWORD", "")


def send_contact_email(name: str, sender_email: str, subject: str, message: str, uploaded_file=None) -> None:
    """Sends the contact form submission (with optional file attachment) to DEFAULT_TO_EMAIL."""
    msg = EmailMessage()
    msg["From"] = SMTP_USER
    msg["To"] = DEFAULT_TO_EMAIL
    msg["Reply-To"] = sender_email
    msg["Subject"] = f"[OralPath AI Contact] {subject}"

    display_name = name.strip() if name.strip() else "Not provided"
    body = (
        f"New contact message from OralPath AI\n"
        f"------------------------------------\n"
        f"Name   : {display_name}\n"
        f"Email  : {sender_email}\n"
        f"Subject: {subject}\n\n"
        f"Message:\n{message}\n"
    )
    msg.set_content(body)

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        maintype, subtype = (uploaded_file.type or "application/octet-stream").split("/", 1)
        msg.add_attachment(
            file_bytes,
            maintype=maintype,
            subtype=subtype,
            filename=uploaded_file.name,
        )

    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.starttls()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.send_message(msg)


# ------------------------------------------------------------------------------
# CONTACT US CARD (Uses the site's frosted-glass card & typography)
# ------------------------------------------------------------------------------
with st.container(border=True):
    st.markdown(
        """
        <div class="op-card-header">
            <h1 class="op-card-title">Contact Us</h1>
            <p class="op-card-sub">For research inquiries, collaboration, or technical support regarding OralPath AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("contact_form", clear_on_submit=True):
        name = st.text_input("Name", placeholder="Your Name")
        email = st.text_input("Email", placeholder="abc@example.com")
        subject = st.text_input("Subject", placeholder="Enter subject")
        message = st.text_area("Message", placeholder="Write your message here...", height=140)
        uploaded_file = None  # Uncomment below if you want file attachments:
        # uploaded_file = st.file_uploader("Upload file", type=None)

        submitted = st.form_submit_button("SEND", type="primary", use_container_width=True)

        if submitted:
            if not email.strip() or not subject.strip() or not message.strip():
                st.error("Please fill in Email, Subject, and Message.")
            elif not SMTP_PASSWORD:
                st.warning(
                    "SMTP credentials are not configured yet. Add `CONTACT_TO_EMAIL`, `SMTP_USER`, "
                    "and `SMTP_PASSWORD` to `.streamlit/secrets.toml` to send emails."
                )
            else:
                try:
                    send_contact_email(name, email.strip(), subject.strip(), message.strip(), uploaded_file)
                    st.success("Your message has been sent successfully!")
                except Exception as exc:
                    st.error(f"Failed to send email: {exc}")