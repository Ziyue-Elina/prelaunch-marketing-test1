from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "marketing_campaigns.csv"


def load_and_clean_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the marketing dataset using pure Pandas."""
    df = pd.read_csv(csv_path, sep=";")
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], errors="coerce")
    df["Income"] = pd.to_numeric(df["Income"], errors="coerce")
    df["Income"] = df["Income"].fillna(df["Income"].median())

    # Remove extreme age/income outliers for cleaner modeling
    df["Age"] = 2026 - df["Year_Birth"]
    df = df[(df["Age"] >= 18) & (df["Age"] <= 95)].copy()
    df = df[df["Income"] < 200000].copy()

    spend_cols = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]
    df["Total_Spend"] = df[spend_cols].sum(axis=1)
    df["Total_Purchases"] = (
        df["NumWebPurchases"] + df["NumCatalogPurchases"] + df["NumStorePurchases"]
    )
    df["Any_Campaign_Accepted"] = (
        df[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "Response"]]
        .max(axis=1)
        .astype(int)
    )
    df["Join_Month"] = df["Dt_Customer"].dt.to_period("M").astype(str)
    return df


def compute_kpis(df: pd.DataFrame) -> dict:
    """Compute top-level KPIs in pure Python/Pandas."""
    return {
        "total_users": int(len(df)),
        "avg_income": float(df["Income"].mean()),
        "total_spend": float(df["Total_Spend"].sum()),
        "response_rate": float(100.0 * df["Any_Campaign_Accepted"].mean()),
    }


def compute_channel_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate purchase volume and average per user across channels."""
    channels = {
        "Web": df["NumWebPurchases"],
        "Catalog": df["NumCatalogPurchases"],
        "Store": df["NumStorePurchases"],
    }
    rows = [
        {
            "Channel": name,
            "Total_Purchases": int(series.sum()),
            "Avg_Per_User": round(float(series.mean()), 2),
        }
        for name, series in channels.items()
    ]
    return pd.DataFrame(rows).sort_values("Total_Purchases", ascending=False)


def compute_conversion_funnel(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 4-stage pre-launch conversion funnel."""
    total = len(df)
    web_visit = int((df["NumWebVisitsMonth"] > 0).sum())
    accepted = int((df["Any_Campaign_Accepted"] == 1).sum())
    web_purchased = int(((df["Any_Campaign_Accepted"] == 1) & (df["NumWebPurchases"] > 0)).sum())
    return pd.DataFrame(
        {
            "Stage": [
                "1. Total Target Audience",
                "2. Landing Page Visit (Web > 0)",
                "3. Campaign Accepted",
                "4. Online Purchase",
            ],
            "Users": [total, web_visit, accepted, web_purchased],
        }
    )


def compute_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly new users and cumulative users for animated charts."""
    valid = df.dropna(subset=["Dt_Customer"]).copy()
    monthly = (
        valid.groupby("Join_Month", as_index=False)
        .agg(
            New_Users=("ID", "count"),
            Accepted_Users=("Any_Campaign_Accepted", "sum"),
            Avg_Spend=("Total_Spend", "mean"),
        )
        .sort_values("Join_Month")
    )
    monthly["Cumulative_Users"] = monthly["New_Users"].cumsum()
    monthly["Cumulative_Accepted"] = monthly["Accepted_Users"].cumsum()
    return monthly


def run_customer_segmentation(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """Cluster customers using K-Means and project to 2D with PCA."""
    features = ["Income", "Total_Spend", "Total_Purchases", "Recency", "NumWebVisitsMonth"]
    X = df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    result = df[["ID", "Income", "Total_Spend", "Total_Purchases", "Any_Campaign_Accepted"]].copy()
    result["Segment"] = [f"Segment {c + 1}" for c in clusters]
    result["PCA_1"] = coords[:, 0]
    result["PCA_2"] = coords[:, 1]
    return result


def train_response_predictor(df: pd.DataFrame, n_estimators: int = 100) -> dict:
    """Train a Random Forest classifier to predict campaign response."""
    feature_cols = [
        "Income",
        "Age",
        "Recency",
        "Total_Spend",
        "NumWebVisitsMonth",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
    ]
    X = df[feature_cols]
    y = df["Any_Campaign_Accepted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    importances = pd.DataFrame(
        {"Feature": feature_cols, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=True)

    return {
        "accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 3),
        "importances": importances,
    }
