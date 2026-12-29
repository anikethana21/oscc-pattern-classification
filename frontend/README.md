# OralPath AI Frontend

Clean Streamlit frontend for **OralPath AI** featuring:

- **Centered upload dialog** before analysis.
- **Equal 50/50 split layout** after analysis:
  - **Left:** Upload WSI dialog box + Analyze button
  - **Right:** Low-opacity WSI heatmap overlay + 5-class slide verdict text (`Normal`, `Pre-cancer`, `Stage 1`, `Stage 2`, `Stage 3`)

## Files
- `app.py` — Main page with top-right hamburger menu, dynamic center → 50/50 split layout, and backend integration hooks
- `pages/About.py` — About page (`/About`, opens in a new tab)
- `pages/Contact.py` — Contact page (`/Contact`, opens in a new tab)
- `styles.css` — Navbar, pure-CSS hamburger menu, glass cards, and layout styling
- `hero1_bg.jpg` — Place your background image here (base64-embedded automatically)
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
