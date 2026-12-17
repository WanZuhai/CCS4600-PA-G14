import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='COVID-19 Deaths Malaysia', layout='wide')

@st.cache_data
def load_data():
    return pd.read_csv('covid_deaths_cleaned.csv', parse_dates=['date'])

df = load_data()

# ---------- Sidebar filters (replaces Power BI slicers) ----------
st.sidebar.header('Filters')
min_d, max_d = df['date'].min().date(), df['date'].max().date()
start, end = st.sidebar.slider('Death date range', min_value=min_d, max_value=max_d,
                               value=(min_d, max_d))
all_states = sorted(df['state'].unique())
states = st.sidebar.multiselect('State', all_states, default=all_states)

all_ages = ['0-17', '18-39', '40-59', '60-74', '75+']
ages = st.sidebar.multiselect('Age group', all_ages, default=all_ages)

nationality = st.sidebar.radio('Nationality', ['All', 'Malaysian', 'Non-Malaysian'], index=0)

f = df[(df['date'].dt.date >= start) & (df['date'].dt.date <= end) & (df['state'].isin(states))
       & (df['age_group'].astype(str).isin(ages))]
if nationality == 'Malaysian':
    f = f[f['malaysian'] == 1]
elif nationality == 'Non-Malaysian':
    f = f[f['malaysian'] == 0]

# ---------- Headline ----------
st.title('COVID-19 deaths in Malaysia, March 2020 to May 2024')
st.caption('Descriptive view. Source: cleaned linelist (CC BY 4.0). Use the sidebar to filter.')

# ---------- KPI cards ----------
monthly = f.groupby(f['date'].dt.to_period('M')).size()
c1, c2, c3, c4 = st.columns(4)
c1.metric('Total deaths', f'{len(f):,}')
c2.metric('Comorbidity %', f'{f["comorb"].mean():.1%}' if len(f) else '-')
c3.metric('Died within 7 days', f'{(f["days_to_death"] <= 7).mean():.1%}' if len(f) else '-')
c4.metric('Peak month', monthly.idxmax().strftime('%b %Y') if len(monthly) else '-')

# ---------- Charts ----------
st.subheader('Monthly deaths')
monthly_df = monthly.rename('deaths').reset_index()
monthly_df['date'] = monthly_df['date'].dt.to_timestamp()
st.plotly_chart(px.line(monthly_df, x='date', y='deaths', markers=True), width='stretch')

left, right = st.columns(2)
with left:
    st.subheader('Deaths by state')
    by_state = f.groupby('state').size().sort_values().reset_index(name='deaths')
    st.plotly_chart(px.bar(by_state, x='deaths', y='state', orientation='h'), width='stretch')
with right:
    st.subheader('Deaths by age group')
    by_age = f.groupby('age_group', observed=True).size().reset_index(name='deaths')
    st.plotly_chart(px.bar(by_age, x='age_group', y='deaths'), width='stretch')

st.subheader('Days from positive test to death')
st.plotly_chart(px.histogram(f, x='days_to_death', nbins=30, range_x=[0, 30]), width='stretch')

# ---------- Predictive view: decision tree, target = BID (brought-in-dead) ----------
# Values taken from the Power BI report's ModelKPI and Confusion Matrix visuals.
# Replace with exported predictions from the Task 4 notebook when available.
st.header('Predictive view: decision tree for brought-in-dead (BID) cases')
st.caption('Test set: 11,184 deaths, of which 2,377 were BID cases.')

TP, FN, FP = 1301, 1076, 2260          # caught, missed, false alarms
TN = 8807 - FP                         # non-BID cases correctly left alone
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * precision * recall / (precision + recall)

k1, k2, k3, k4 = st.columns(4)
k1.metric('F1 (BID class)', f'{f1:.3f}')
k2.metric('Recall', f'{recall:.1%}')
k3.metric('Precision', f'{precision:.1%}')
k4.metric('Baseline F1 (always "not BID")', '0.000')

st.subheader('Confusion matrix')
cm = pd.DataFrame({'Predicted BID': [TP, FP], 'Predicted not BID': [FN, TN]},
                  index=['Actual BID', 'Actual not BID'])
st.dataframe(cm)
st.write(f'The model caught {TP:,} of {TP + FN:,} BID cases and raised {FP:,} false alarms '
         f'among {8807:,} non-BID cases. It suits broad screening, not individual decisions.')
