# Retail Sales Analytics Dashboard

A Streamlit dashboard for analyzing quarterly retail sales tax data by county and city. The app includes interactive filters, KPI summary cards, line/bar/pie charts, a searchable data table, and a Linear Regression model for predicting taxable sales.

## Features

- Interactive sidebar filters for year, county, city, and search terms
- KPI cards for total sales, average sales, top region, and total tax
- Sales charts by year, county, quarter, and city
- Linear Regression model with an actual-vs-predicted view and a prediction form
- Searchable data table with sorting and filtering
- Glassmorphism-style dark UI with hover animations

## Requirements

- Python 3.10+
- Streamlit
- Pandas
- Plotly
- scikit-learn

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Run the App

From the project root, run:

```bash
streamlit run Pythonproject/project.py
```

If you prefer to start it directly from VS Code terminal, you can also run:

```bash
python Pythonproject/project.py
```

## Dataset

The app currently uses a CSV file at this path:

```text
C:\Users\lenovo\Downloads\Quarterly_Retail_Sales_Tax_Data_by_County_and_City.csv
```

If you move the dataset, update `DATA_PATH` in `Pythonproject/project.py`.

## Project Structure

- `Pythonproject/project.py` - main Streamlit dashboard
- `Pythonproject/requirements.txt` - Python dependencies
- `README.md` - project overview and run instructions

## Notes

- Running the app with `streamlit run` is the recommended method for GitHub demos and local testing.
- The app includes animated cards, hover effects, and a page-wide visual style.
