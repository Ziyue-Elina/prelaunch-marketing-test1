# prelaunch-marketing-test

Hi there! This is a pure Python data analysis and machine learning project built to explore how **pre-launch marketing campaigns** perform. It is designed like an undergraduate capstone project—simple enough to read and run in minutes, but complete with real data, interactive sliders, animated charts, and machine learning models.

## What This Project Does

Instead of using SQL or heavy databases, everything runs in **pure Python** (`pandas`, `scikit-learn`, `plotly`, and `streamlit`):

1. **Funnel & Channel Breakdown**: See which channels (Web, Catalog, Store) drive the most purchases and where potential customers drop off.
2. **Animated Growth Timeline**: Hit the **Play** button to watch how the audience and campaign responders grow month by month.
3. **Customer Segmentation (K-Means + PCA)**: Drag the slider to group customers into 2–6 personas and see them plotted in 2D space.
4. **Response Predictor & Budget Simulator**: A Random Forest model predicts who is most likely to respond, and a budget slider lets you estimate clicks, conversions, and acquisition cost (CAC) for your next launch.

## Project Files

```text
prelaunch-marketing-test/
├── app.py                      # Main Streamlit dashboard with sliders & animations
├── src/
│   └── analytics.py            # Pure Python data cleaning, ML, and metrics
├── data/
│   └── marketing_campaigns.csv # Real public marketing dataset (2,240 rows)
├── GLOSSARY.md                 # Plain-English definitions of key terms
└── requirements.txt            # Python packages needed to run the app
```

## How to Run It on Your Computer

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the dashboard:
   ```bash
   streamlit run app.py
   ```
3. Your browser will open automatically. Try dragging the income, age, and cluster sliders!

## Putting It Online (GitHub + Streamlit Cloud)

1. Push this folder to a GitHub repository named `prelaunch-marketing-test`.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/), connect your GitHub account, and pick `app.py`.
3. In a minute or two, you'll have a live, interactive link you can share in your portfolio.
