# 🔬 SmartLabel AI

**Understand what's in a product from a photo of its label.**

SmartLabel AI reads the ingredient list on food, snacks, shampoo, skincare and cosmetics, then explains each ingredient, flags possible concerns and gives the product an overall risk score.

### [▶ Try the live demo](https://smartlabel-ai-b5rzf46ferrcvubjfijax4.streamlit.app/)

## Screenshots

Results for a made-up sample label:

![Sample label uploaded and ready to analyze](screenshots/upload.jpg)

![Results with a risk score of 6 out of 10 and a summary](screenshots/results.jpg)

## Features

- **Ingredient extraction:** lists the ingredients visible in the photo
- **Risk rating for each ingredient:** safe, low, medium or high, with a short reason
- **Allergen detection:** highlights common allergens such as peanuts and gluten, and marks each ingredient that contains one
- **Overall risk score:** from 1 (safest) to 10 (most concerning)
- **Red flags and beneficial ingredients:** shown separately for a quick read
- **Summary and recommendations:** in plain English

## How it works

1. Upload a photo of the label (JPG, PNG or WebP).
2. Optionally choose a product category to guide the analysis.
3. Click **Analyze Label**. The photo is sent to Google Gemini, which returns structured results for the app to display.

If a Gemini model is busy or unavailable, the app automatically tries the next one in its list.

## Built with

- [Streamlit](https://streamlit.io) for the web interface
- [Google Gemini](https://ai.google.dev) for image analysis
- [Pillow](https://python-pillow.org) for image handling

## Run it locally

You need Python 3.11 or newer and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

**1. Get the code**

```bash
git clone https://github.com/abhishekredstar/smartlabel-ai.git
cd smartlabel-ai
```

**2. Install the dependencies**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

**3. Add your API key**

Create a file named `.streamlit/secrets.toml` containing:

```toml
GEMINI_API_KEY = "your-key-here"
```

Git ignores this file, so your key stays out of the repository. You can also set `GEMINI_API_KEY` as an environment variable.

**4. Start the app**

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`.

## Deploy to Streamlit Community Cloud

1. Fork this repository, or push your own copy to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select the repository, the `main` branch and `app.py`.
4. Under **Advanced settings**, add your `GEMINI_API_KEY` in the secrets box, in the same format as above.
5. Click **Deploy**.

## Tips for a good photo

- Use even lighting and avoid glare.
- Fill the frame with the ingredient list.
- Hold steady so the text is sharp.

## Project structure

```
smartlabel-ai/
├── app.py             # The interface, Gemini request and results display
├── requirements.txt   # Python dependencies
├── .streamlit/        # Theme settings
├── screenshots/       # Images used in this README
└── README.md
```

## Privacy and disclaimer

Uploaded photos are sent to Google Gemini for analysis, so avoid including personal information in them.

Results are AI-generated, may be incomplete or wrong, and are for education only. They are not medical or dietary advice. If you have an allergy or health condition, always check the label yourself and ask a qualified professional.

## Author

Made by **Abhishek Biswal** ([@abhishekredstar](https://github.com/abhishekredstar))
