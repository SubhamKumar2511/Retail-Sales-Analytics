from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(r"C:\Users\lenovo\Downloads\Quarterly_Retail_Sales_Tax_Data_by_County_and_City.csv")


def load_data(path: Path) -> pd.DataFrame:
	if not path.exists():
		raise FileNotFoundError(
			f"Dataset not found at {path}. Update DATA_PATH or upload the CSV in the app."
		)

	df = pd.read_csv(path)
	df.columns = [col.strip() for col in df.columns]
	return df


def to_numeric(series: pd.Series) -> pd.Series:
	return pd.to_numeric(series, errors="coerce").fillna(0)


def make_one_hot_encoder() -> OneHotEncoder:
	try:
		return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
	except TypeError:
		return OneHotEncoder(handle_unknown="ignore", sparse=False)


def get_model_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
	numeric_candidates = ["Year", "Number of Returns"]
	categorical_candidates = ["County", "City", "Quarter"]
	numeric_features = [column for column in numeric_candidates if column in df.columns]
	categorical_features = [column for column in categorical_candidates if column in df.columns]
	return numeric_features, categorical_features


@st.cache_resource(show_spinner=False)
def train_sales_model(df: pd.DataFrame):
	target_column = "Taxable Sales"
	numeric_features, categorical_features = get_model_columns(df)
	feature_columns = numeric_features + categorical_features

	if not feature_columns:
		raise ValueError("No model features are available in the dataset.")

	model_df = df[feature_columns + [target_column]].copy()
	model_df[target_column] = to_numeric(model_df[target_column])
	for column in numeric_features:
		model_df[column] = to_numeric(model_df[column])
	for column in categorical_features:
		model_df[column] = model_df[column].fillna("Unknown").astype(str)

	model_df = model_df.dropna(subset=[target_column])
	if len(model_df) < 8 or model_df[target_column].nunique() < 2:
		raise ValueError("Not enough data to train a sales prediction model.")

	X = model_df[feature_columns]
	y = model_df[target_column]
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

	preprocessor = ColumnTransformer(
		transformers=[
			("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
			(
				"cat",
				Pipeline(
					[
						("imputer", SimpleImputer(strategy="most_frequent")),
						("encoder", make_one_hot_encoder()),
					]
				),
				categorical_features,
			),
		],
	)

	model = Pipeline(
		steps=[
			("preprocessor", preprocessor),
			("regressor", LinearRegression()),
		]
	)
	model.fit(X_train, y_train)
	predictions = model.predict(X_test)

	metrics = {
		"mae": float(mean_absolute_error(y_test, predictions)),
		"rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
		"r2": float(r2_score(y_test, predictions)),
		"train_rows": int(len(X_train)),
		"test_rows": int(len(X_test)),
		"feature_count": int(len(feature_columns)),
	}

	comparison = pd.DataFrame(
		{
			"Actual Sales": y_test.to_numpy(),
			"Predicted Sales": predictions,
		}
	)

	try:
		feature_names = model.named_steps["preprocessor"].get_feature_names_out()
		coefficients = pd.DataFrame(
			{
				"Feature": feature_names,
				"Coefficient": model.named_steps["regressor"].coef_,
			}
		).assign(AbsCoefficient=lambda frame: frame["Coefficient"].abs())
		coefficients = coefficients.sort_values("AbsCoefficient", ascending=False).drop(columns=["AbsCoefficient"])
	except Exception:
		coefficients = pd.DataFrame()

	return model, metrics, comparison, coefficients, feature_columns, numeric_features, categorical_features


def build_prediction_row(
	feature_columns: list[str],
	numeric_features: list[str],
	values: dict[str, Any],
) -> pd.DataFrame:
	row: dict[str, Any] = {}
	for column in feature_columns:
		if column in numeric_features:
			row[column] = float(values.get(column, 0))
		else:
			row[column] = str(values.get(column, "Unknown"))
	return pd.DataFrame([row], columns=feature_columns)


def add_glass_css() -> None:
	st.markdown(
		"""
		<style>
		:root {
			--bg: #050814;
			--bg-2: #0a1020;
			--panel: rgba(10, 16, 32, 0.78);
			--panel-strong: rgba(8, 12, 24, 0.94);
			--stroke: rgba(255, 255, 255, 0.10);
			--text: #eef2ff;
			--muted: #a7b0d6;
			--accent: #6ee7ff;
			--accent-2: #8b5cf6;
			--good: #34d399;
			--warn: #f59e0b;
		}

		.stApp {
			background:
				radial-gradient(circle at top left, rgba(110, 231, 255, 0.20), transparent 24%),
				radial-gradient(circle at top right, rgba(139, 92, 246, 0.26), transparent 26%),
				linear-gradient(135deg, #040712 0%, #08101f 42%, #0d1428 100%);
			color: var(--text);
			transition: filter 180ms ease, background 180ms ease;
		}

		.stApp:hover {
			filter: brightness(1.04) saturate(1.05);
		}

		.stApp::before,
		.stApp::after {
			content: "";
			position: fixed;
			inset: auto;
			pointer-events: none;
			z-index: 0;
			filter: blur(18px);
			opacity: 0.8;
			animation: drift 14s ease-in-out infinite;
		}

		.stApp::before {
			top: 8%;
			right: 6%;
			width: 180px;
			height: 180px;
			border-radius: 50%;
			background: rgba(110, 231, 255, 0.18);
		}

		.stApp::after {
			bottom: 6%;
			left: 8%;
			width: 220px;
			height: 220px;
			border-radius: 42% 58% 61% 39% / 44% 40% 60% 56%;
			background: rgba(139, 92, 246, 0.16);
			animation-delay: -7s;
		}

		.stApp:hover::before,
		.stApp:hover::after {
			opacity: 1;
			filter: blur(14px);
		}

		.stApp:hover .hero,
		.stApp:hover .glass-card,
		.stApp:hover [data-testid="stMetric"],
		.stApp:hover div[data-testid="stDataFrame"],
		.stApp:hover div[data-testid="stPlotlyChart"] {
			box-shadow: 0 22px 54px rgba(0,0,0,0.42);
		}

		.stApp:hover .hero {
			transform: translateY(-2px);
		}

		.stApp:hover .glass-card,
		.stApp:hover [data-testid="stMetric"],
		.stApp:hover div[data-testid="stDataFrame"],
		.stApp:hover div[data-testid="stPlotlyChart"] {
			transform: translateY(-1px);
		}

		.block-container {
			padding-top: 1.2rem;
			padding-bottom: 2.5rem;
			position: relative;
			z-index: 1;
		}

		.hero {
			background: linear-gradient(135deg, rgba(110,231,255,0.10), rgba(139,92,246,0.18));
			border: 1px solid var(--stroke);
			backdrop-filter: blur(18px);
			border-radius: 26px;
			padding: 1.4rem 1.5rem;
			box-shadow: 0 26px 68px rgba(0,0,0,0.38);
			margin-bottom: 1rem;
			transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease, filter 180ms ease;
			position: relative;
			overflow: hidden;
		}

		.hero::after {
			content: "";
			position: absolute;
			inset: 0;
			background: linear-gradient(120deg, transparent 20%, rgba(255,255,255,0.08) 50%, transparent 80%);
			transform: translateX(-120%);
			transition: transform 500ms ease;
			pointer-events: none;
		}

		.hero:hover {
			transform: translateY(-4px) scale(1.006);
			box-shadow: 0 36px 90px rgba(0,0,0,0.48), 0 0 0 1px rgba(110, 231, 255, 0.16);
			border-color: rgba(110, 231, 255, 0.28);
			filter: brightness(1.06);
		}

		.hero:hover::after {
			transform: translateX(120%);
		}

		.hero h1 {
			margin: 0;
			font-size: clamp(2rem, 4vw, 3.2rem);
			line-height: 1.05;
			color: var(--text);
		}

		.hero p {
			margin: 0.55rem 0 0;
			color: var(--muted);
			font-size: 1rem;
		}

		.glass-card {
			background: var(--panel);
			border: 1px solid var(--stroke);
			backdrop-filter: blur(16px);
			border-radius: 22px;
			padding: 1rem 1rem 0.85rem;
			box-shadow: 0 18px 46px rgba(0,0,0,0.34);
			transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease, background 180ms ease;
			animation: fadeUp 480ms ease both;
		}

		.kpi-card {
			position: relative;
			overflow: hidden;
			transform-origin: center;
			animation: floatSoft 6.5s ease-in-out infinite;
		}

		.kpi-card.float-1 {
			animation-delay: 0s;
		}

		.kpi-card.float-2 {
			animation-delay: 0.6s;
		}

		.kpi-card.float-3 {
			animation-delay: 1.2s;
		}

		.kpi-card.float-4 {
			animation-delay: 1.8s;
		}

		.kpi-card::after {
			content: "";
			position: absolute;
			inset: 0;
			border-radius: inherit;
			pointer-events: none;
			opacity: 0;
			background: linear-gradient(135deg, transparent 20%, rgba(255,255,255,0.10) 48%, transparent 78%);
			transform: translateX(-120%);
			transition: opacity 180ms ease, transform 600ms ease;
		}

		.glass-card::before,
		[data-testid="stMetric"]::before,
		div[data-testid="stDataFrame"]::before,
		div[data-testid="stPlotlyChart"]::before {
			content: "";
			position: absolute;
			inset: 0;
			border-radius: inherit;
			pointer-events: none;
			opacity: 0;
			background: linear-gradient(120deg, transparent 22%, rgba(255,255,255,0.12) 50%, transparent 78%);
			transform: translateX(-120%);
			transition: transform 600ms ease, opacity 180ms ease;
		}

		.glass-card:hover {
			transform: translateY(-5px) scale(1.01);
			box-shadow: 0 28px 72px rgba(0,0,0,0.46), 0 0 0 1px rgba(110, 231, 255, 0.10);
			border-color: rgba(110, 231, 255, 0.26);
		}

		.kpi-card:hover {
			transform: translateY(-8px) scale(1.02);
			box-shadow: 0 34px 84px rgba(0,0,0,0.52), 0 0 0 1px rgba(110, 231, 255, 0.18);
			border-color: rgba(110, 231, 255, 0.32);
		}

		.kpi-card:hover::after {
			opacity: 1;
			transform: translateX(120%);
		}

		.kpi-card:hover .kpi-label,
		.kpi-card:hover .kpi-value,
		.kpi-card:hover .kpi-sub {
			transform: translateY(-1px);
		}

		.kpi-label,
		.kpi-value,
		.kpi-sub {
			transition: transform 180ms ease, color 180ms ease, letter-spacing 180ms ease;
		}

		.kpi-card:hover .kpi-label {
			color: #d8e9ff;
		}

		.kpi-card:hover .kpi-value {
			color: #ffffff;
		}

		.kpi-card:hover .kpi-sub {
			color: #cad4f2;
		}

		.glass-card:hover::before,
		[data-testid="stMetric"]:hover::before,
		div[data-testid="stDataFrame"]:hover::before,
		div[data-testid="stPlotlyChart"]:hover::before {
			opacity: 1;
			transform: translateX(120%);
		}

		.kpi-label {
			color: var(--muted);
			font-size: 0.85rem;
			margin: 0 0 0.25rem;
			text-transform: uppercase;
			letter-spacing: 0.12em;
		}

		.kpi-value {
			color: var(--text);
			font-size: clamp(1.5rem, 3vw, 2.2rem);
			font-weight: 700;
			margin: 0;
		}

		.kpi-sub {
			margin: 0.35rem 0 0;
			color: var(--muted);
			font-size: 0.92rem;
		}

		.section-title {
			color: var(--text);
			font-size: 1.05rem;
			font-weight: 700;
			margin: 0 0 0.65rem;
			transition: transform 160ms ease, color 160ms ease, letter-spacing 160ms ease;
			display: inline-block;
		}

		.section-title:hover {
			transform: translateX(4px);
			color: #ffffff;
			letter-spacing: 0.02em;
		}

		.stSidebar {
			background: rgba(9, 14, 26, 0.92);
			border-right: 1px solid rgba(255,255,255,0.06);
		}

		.stSidebar h2, .stSidebar h3, .stSidebar label, .stSidebar p, .stSidebar div {
			color: #eef2ff;
		}

		.stDataFrame, .stPlotlyChart {
			background: transparent;
		}

		div[data-testid="stDataFrame"] {
			border-radius: 18px;
			overflow: hidden;
			border: 1px solid rgba(255,255,255,0.08);
		}

		.metric-box {
			background: rgba(255,255,255,0.03);
			border: 1px solid rgba(255,255,255,0.06);
			border-radius: 18px;
			padding: 0.75rem 1rem;
		}

		@keyframes fadeUp {
			from {
				opacity: 0;
				transform: translateY(10px);
			}
			to {
				opacity: 1;
				transform: translateY(0);
			}
		}

		@keyframes drift {
			0%, 100% {
				transform: translate3d(0, 0, 0) scale(1);
			}
			50% {
				transform: translate3d(-12px, 10px, 0) scale(1.08);
			}
		}

		@keyframes pulseGlow {
			0%, 100% {
				box-shadow: 0 0 0 0 rgba(110, 231, 255, 0.0);
			}
			50% {
				box-shadow: 0 0 0 10px rgba(110, 231, 255, 0.08);
			}
		}

		@keyframes floatSoft {
			0%, 100% {
				transform: translateY(0);
			}
			50% {
				transform: translateY(-3px);
			}
		}

		[data-testid="stMetric"] {
			background: rgba(255,255,255,0.04);
			border: 1px solid rgba(255,255,255,0.08);
			border-radius: 18px;
			padding: 0.75rem 0.9rem;
			box-shadow: 0 14px 30px rgba(0,0,0,0.30);
			transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
			animation: fadeUp 480ms ease both;
			position: relative;
			overflow: hidden;
		}

		[data-testid="stMetric"]:hover {
			transform: translateY(-4px) scale(1.01);
			box-shadow: 0 24px 44px rgba(0,0,0,0.42), 0 0 0 1px rgba(110, 231, 255, 0.14);
			border-color: rgba(110, 231, 255, 0.24);
		}

		.stButton button {
			border-radius: 999px;
			border: 1px solid rgba(255,255,255,0.12);
			background: linear-gradient(135deg, rgba(110,231,255,0.14), rgba(139,92,246,0.26));
			color: var(--text);
			transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease, filter 160ms ease;
			animation: fadeUp 480ms ease both;
		}

		.stButton button:hover {
			transform: translateY(-2px) scale(1.01);
			box-shadow: 0 18px 34px rgba(0,0,0,0.40), 0 0 0 1px rgba(110, 231, 255, 0.14);
			border-color: rgba(110, 231, 255, 0.38);
			filter: brightness(1.1);
		}

		.stButton button:active {
			transform: translateY(0) scale(0.98);
			animation: pulseGlow 260ms ease;
		}

		.stButton button:focus-visible,
		button:focus-visible,
		input:focus-visible,
		textarea:focus-visible {
			outline: 2px solid rgba(110, 231, 255, 0.72);
			outline-offset: 2px;
		}

		[data-baseweb="select"] > div,
		[data-baseweb="input"] > div,
		textarea {
			transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
		}

		[data-baseweb="select"]:hover > div,
		[data-baseweb="input"]:hover > div,
		textarea:hover {
			transform: translateY(-1px);
		}

		[data-baseweb="select"]:focus-within > div,
		[data-baseweb="input"]:focus-within > div,
		textarea:focus {
			box-shadow: 0 0 0 1px rgba(110, 231, 255, 0.36), 0 0 0 8px rgba(110, 231, 255, 0.10);
			border-color: rgba(110, 231, 255, 0.36);
		}

		div[data-testid="stDataFrame"],
		div[data-testid="stPlotlyChart"] {
			transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease, filter 180ms ease;
			animation: fadeUp 520ms ease both;
			position: relative;
			overflow: hidden;
		}

		div[data-testid="stDataFrame"]:hover,
		div[data-testid="stPlotlyChart"]:hover {
			transform: translateY(-5px) scale(1.005);
			box-shadow: 0 26px 50px rgba(0,0,0,0.40), 0 0 0 1px rgba(139, 92, 246, 0.12);
			filter: brightness(1.05);
		}

		div[data-testid="stDataFrame"]:hover {
			border-color: rgba(110, 231, 255, 0.24);
		}

		div[data-testid="stPlotlyChart"]:hover {
			border-color: rgba(139, 92, 246, 0.24);
		}

		.stSidebar [data-testid="stSidebarNav"],
		.stSidebar [data-testid="stMarkdownContainer"],
		.stSidebar [data-baseweb="select"] > div,
		.stSidebar input {
			transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
		}

		.stSidebar [data-baseweb="select"]:hover > div,
		.stSidebar input:hover {
			transform: translateX(2px);
		}
		</style>
		""",
		unsafe_allow_html=True,
	)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	for column in ["Fiscal Year", "Year", "County_Number", "Number of Returns", "Taxable Sales", "Computed Tax", "Percent of Tax", "FIPS County Code", "Primary Lat Dec", "Primary Long Dec"]:
		if column in df.columns:
			df[column] = to_numeric(df[column])

	for column in ["Quarter", "Quarter Ending", "County", "City", "County Primary Point"]:
		if column in df.columns:
			df[column] = df[column].fillna("Unknown").astype(str)

	return df


@st.cache_data(show_spinner=False)
def prepare_data() -> pd.DataFrame:
	return clean_data(load_data(DATA_PATH))


def format_money(value: float) -> str:
	return f"${value:,.0f}"


def kpi_card(label: str, value: str, subtitle: str) -> None:
	card_classes = {
		"Total Sales": "kpi-card float-1",
		"Average Sales": "kpi-card float-2",
		"Top Region": "kpi-card float-3",
		"Total Tax": "kpi-card float-4",
	}
	card_class = card_classes.get(label, "kpi-card")
	st.markdown(
		f"""
		<div class="glass-card {card_class}">
			<p class="kpi-label">{label}</p>
			<p class="kpi-value">{value}</p>
			<p class="kpi-sub">{subtitle}</p>
		</div>
		""",
		unsafe_allow_html=True,
	)


def make_plot(fig):
	fig.update_layout(
		paper_bgcolor="rgba(0,0,0,0)",
		plot_bgcolor="rgba(255,255,255,0.02)",
		font=dict(color="#eef2ff", family="Inter, Segoe UI, sans-serif"),
		margin=dict(l=20, r=20, t=40, b=20),
		hoverlabel=dict(bgcolor="#0f172a", bordercolor="rgba(255,255,255,0.12)", font_color="#eef2ff"),
	)
	fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")
	fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")
	return fig


def main() -> None:
	st.set_page_config(
		page_title="Retail Sales Analytics Dashboard",
		page_icon="📊",
		layout="wide",
		initial_sidebar_state="expanded",
	)
	add_glass_css()

	st.markdown(
		"""
		<div class="hero">
			<h1>Retail Sales Analytics Dashboard</h1>
			<p>Interactive, glassmorphism-style analysis of quarterly retail sales tax data with filters, KPIs, charts, and searchable records.</p>
		</div>
		""",
		unsafe_allow_html=True,
	)

	try:
		df = prepare_data()
	except FileNotFoundError as exc:
		st.error(str(exc))
		st.stop()
		return

	required_columns = {"Year", "County", "City", "Taxable Sales", "Computed Tax"}
	missing = required_columns - set(df.columns)
	if missing:
		st.error(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
		st.stop()
		return

	st.sidebar.markdown("## Filters")
	st.sidebar.caption("Use the controls below to narrow the dashboard.")

	year_options = sorted([int(y) for y in df["Year"].dropna().unique()])
	county_options = sorted(df["County"].dropna().astype(str).unique().tolist())
	city_options = sorted(df["City"].dropna().astype(str).unique().tolist())

	selected_years = st.sidebar.multiselect("Year", year_options, default=year_options)
	selected_counties = st.sidebar.multiselect("County", county_options, default=county_options[: min(10, len(county_options))])
	selected_cities = st.sidebar.multiselect("City", city_options, default=[])
	search_term = st.sidebar.text_input("Search table", placeholder="Search by county, city, quarter, or year")

	filtered = df.copy()
	if selected_years:
		filtered = filtered[filtered["Year"].isin(selected_years)]
	if selected_counties:
		filtered = filtered[filtered["County"].astype(str).isin(selected_counties)]
	if selected_cities:
		filtered = filtered[filtered["City"].astype(str).isin(selected_cities)]

	if search_term:
		mask = pd.Series(False, index=filtered.index)
		for column in ["County", "City", "Quarter", "Quarter Ending", "Year"]:
			if column in filtered.columns:
				mask = mask | filtered[column].astype(str).str.contains(search_term, case=False, na=False)
		filtered = filtered[mask]

	if filtered.empty:
		st.warning("No records match the current filters. Try broadening the selection.")
		st.stop()
		return

	sales = filtered["Taxable Sales"].fillna(0)
	tax = filtered["Computed Tax"].fillna(0)
	total_sales = float(sales.sum())
	avg_sales = float(sales.mean())
	top_county = filtered.groupby("County", as_index=False).agg({"Taxable Sales": "sum"})
	top_county = top_county.sort_values(by="Taxable Sales", ascending=False).head(1)
	top_region = top_county.iloc[0]["County"] if not top_county.empty else "N/A"

	col1, col2, col3, col4 = st.columns(4)
	with col1:
		kpi_card("Total Sales", format_money(total_sales), f"{len(filtered):,} filtered rows")
	with col2:
		kpi_card("Average Sales", format_money(avg_sales), "Average taxable sales per record")
	with col3:
		kpi_card("Top Region", top_region, "Highest taxable sales by county")
	with col4:
		kpi_card("Total Tax", format_money(float(tax.sum())), "Computed tax across the filtered set")

	st.markdown("<div class='section-title'>Interactive Charts</div>", unsafe_allow_html=True)
	chart_col1, chart_col2 = st.columns((1.35, 1))

	with chart_col1:
		yearly = filtered.groupby("Year", as_index=False).agg({"Taxable Sales": "sum"})
		yearly = yearly.sort_values(by="Year")
		fig_line = px.line(
			yearly,
			x="Year",
			y="Taxable Sales",
			markers=True,
			title="Taxable Sales Over Time",
			template="plotly_dark",
		)
		fig_line = make_plot(fig_line)
		fig_line.update_traces(line=dict(color="#6ee7ff", width=4), marker=dict(size=9, color="#8b5cf6"))
		st.plotly_chart(fig_line, width="stretch")

	with chart_col2:
		county_sales = filtered.groupby("County", as_index=False).agg({"Taxable Sales": "sum"})
		county_sales = county_sales.sort_values(by="Taxable Sales", ascending=False).head(10)
		fig_bar = px.bar(
			county_sales,
			x="Taxable Sales",
			y="County",
			orientation="h",
			title="Top Counties by Sales",
			template="plotly_dark",
		)
		fig_bar = make_plot(fig_bar)
		fig_bar.update_traces(marker_color="#8b5cf6", hovertemplate="County=%{y}<br>Sales=%{x:$,.0f}<extra></extra>")
		st.plotly_chart(fig_bar, width="stretch")

	chart_col3, chart_col4 = st.columns((1, 1))
	with chart_col3:
		quarter_sales = filtered.groupby("Quarter", as_index=False)["Taxable Sales"].sum()
		if quarter_sales.empty:
			quarter_sales = pd.DataFrame({"Quarter": ["Unknown"], "Taxable Sales": [0]})
		fig_pie = px.pie(
			quarter_sales,
			names="Quarter",
			values="Taxable Sales",
			title="Sales Share by Quarter",
			hole=0.45,
			template="plotly_dark",
		)
		fig_pie = make_plot(fig_pie)
		fig_pie.update_traces(textinfo="percent+label", marker=dict(line=dict(color="#0b1020", width=2)))
		st.plotly_chart(fig_pie, width="stretch")

	with chart_col4:
		city_trend = filtered.groupby(["Year", "City"], as_index=False).agg({"Taxable Sales": "sum"})
		city_trend = city_trend.sort_values(by="Year")
		top_cities = (
			city_trend.groupby("City", as_index=False).agg({"Taxable Sales": "sum"}).nlargest(5, "Taxable Sales")["City"].tolist()
		)
		city_trend = city_trend[city_trend["City"].isin(top_cities)]
		fig_city = px.line(
			city_trend,
			x="Year",
			y="Taxable Sales",
			color="City",
			markers=True,
			title="Top City Trends",
			template="plotly_dark",
		)
		fig_city = make_plot(fig_city)
		fig_city.update_traces(line_width=3)
		st.plotly_chart(fig_city, width="stretch")

	st.markdown("<div class='section-title'>Linear Regression Model</div>", unsafe_allow_html=True)
	try:
		model, model_metrics, comparison, coefficients, feature_columns, numeric_features, categorical_features = train_sales_model(df)
		st.caption("The model is trained on the full cleaned dataset using Year and available location fields.")

		ml_metrics_col1, ml_metrics_col2, ml_metrics_col3 = st.columns(3)
		with ml_metrics_col1:
			st.metric("MAE", format_money(model_metrics["mae"]), "Average absolute error")
		with ml_metrics_col2:
			st.metric("RMSE", format_money(model_metrics["rmse"]), "Typical prediction error")
		with ml_metrics_col3:
			st.metric("R2 Score", f"{model_metrics['r2']:.3f}", f"{model_metrics['train_rows']:,} train / {model_metrics['test_rows']:,} test")

		ml_col1, ml_col2 = st.columns((1.15, 0.85))
		with ml_col1:
			if not comparison.empty:
				max_value = float(max(comparison["Actual Sales"].max(), comparison["Predicted Sales"].max()))
				fig_ml = px.scatter(
					comparison,
					x="Actual Sales",
					y="Predicted Sales",
					title="Actual vs Predicted Sales",
					template="plotly_dark",
					opacity=0.78,
				)
				fig_ml.add_shape(
					type="line",
					x0=0,
					y0=0,
					x1=max_value,
					y1=max_value,
					line=dict(color="#34d399", dash="dash", width=2),
				)
				fig_ml = make_plot(fig_ml)
				st.plotly_chart(fig_ml, width="stretch")

			if not coefficients.empty:
				st.markdown("**Top model coefficients**")
				st.dataframe(coefficients.head(10), width="stretch", hide_index=True)

		with ml_col2:
			with st.form("sales_prediction_form"):
				prediction_values: dict[str, object] = {}
				if "Year" in feature_columns:
					default_year = int(selected_years[0]) if selected_years else year_options[0]
					prediction_values["Year"] = st.selectbox("Year", year_options, index=year_options.index(default_year))
				if "Number of Returns" in feature_columns:
					default_returns = float(filtered["Number of Returns"].median()) if "Number of Returns" in filtered.columns else 0.0
					prediction_values["Number of Returns"] = st.number_input(
						"Number of Returns",
						min_value=0.0,
						value=max(0.0, default_returns),
						step=1.0,
					)
				if "County" in feature_columns:
					default_county = selected_counties[0] if selected_counties else county_options[0]
					prediction_values["County"] = st.selectbox("County", county_options, index=county_options.index(default_county))
				if "City" in feature_columns:
					default_city = selected_cities[0] if selected_cities else city_options[0]
					prediction_values["City"] = st.selectbox("City", city_options, index=city_options.index(default_city))
				if "Quarter" in feature_columns:
					quarter_options = sorted(df["Quarter"].dropna().astype(str).unique().tolist()) if "Quarter" in df.columns else ["Unknown"]
					default_quarter = quarter_options[0]
					prediction_values["Quarter"] = st.selectbox("Quarter", quarter_options, index=quarter_options.index(default_quarter))

				submit_prediction = st.form_submit_button("Predict taxable sales")

			if submit_prediction:
				prediction_row = build_prediction_row(feature_columns, numeric_features, prediction_values)
				predicted_sales = float(model.predict(prediction_row)[0])
				st.success(f"Predicted taxable sales: {format_money(predicted_sales)}")
				st.caption("This is a baseline linear regression model for the CA2 requirement.")

		st.caption(f"Model uses {model_metrics['feature_count']} feature(s): {', '.join(feature_columns)}")
	except ValueError as exc:
		st.warning(str(exc))

	st.markdown("<div class='section-title'>Searchable Table</div>", unsafe_allow_html=True)
	display_columns = [col for col in ["Fiscal Year", "Year", "Quarter", "County", "City", "Number of Returns", "Taxable Sales", "Computed Tax", "Percent of Tax"] if col in filtered.columns]
	table_df = filtered[display_columns].copy()
	sort_columns = [col for col in ["Year", "Taxable Sales"] if col in table_df.columns]
	if sort_columns:
		table_df = table_df.sort_values(by=sort_columns, ascending=[True,False][: len(sort_columns)])

	st.dataframe(
		table_df,
		width="stretch",
		hide_index=True,
		height=520,
	)

	st.caption("Tip: use the sidebar search box to find specific counties, cities, quarters, or years.")


def launch_streamlit_app() -> None:
	script_path = Path(__file__).resolve()
	subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(script_path)])


if __name__ == "__main__":
	if get_script_run_ctx() is None:
		launch_streamlit_app()
	else:
		main()
