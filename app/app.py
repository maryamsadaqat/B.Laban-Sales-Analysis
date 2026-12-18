"""B.Laban Sales Studio: predict, explore and inspect the B.Laban sales model.
Run with:  streamlit run app.py"""
from pathlib import Path
import numpy as np, pandas as pd, joblib, sklearn
import plotly.express as px, plotly.graph_objects as go
import streamlit as st

from train_model import train, make_features, holdout, DATA
from results import CV, TUNING, GRID

HERE = Path(__file__).parent

# ---- theme: change these colours to restyle the whole app --------------------
CREAM, MILK, COCOA, MUTED, SAND = '#FBF5EA', '#FFFFFF', '#3A2618', '#8A7766', '#EADFCB'
BERRY, CARAMEL, PISTA, GREY = '#C8385B', '#C9893C', '#6E9B7B', '#B9AA98'
TAX = 0.14

st.set_page_config(page_title='B.Laban Sales Studio', page_icon='🍨', layout='wide', initial_sidebar_state='collapsed')

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Fraunces:opsz,wght@9..144,500;9..144,700&display=swap');
html, body, [class*="css"], .stApp {{font-family: 'DM Sans', 'Segoe UI', sans-serif;}}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{display: none;}}
header[data-testid="stHeader"] {{background: {CREAM}; border-bottom: 1px solid {SAND};}}
.block-container {{padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1180px;}}
h1, h2, h3 {{font-family: 'Fraunces', Georgia, serif !important; color: {COCOA}; letter-spacing: -0.01em;}}
h1 {{font-size: 2.3rem !important; margin-bottom: .2rem;}}
.hero {{padding: 44px 0 10px 0;}}
.hero .eyebrow {{color: {BERRY}; font-weight: 700; letter-spacing: .14em; font-size: .8rem; text-transform: uppercase;}}
.hero h1 {{font-size: 3.6rem !important; line-height: 1.04; margin: 10px 0 14px 0;}}
.hero h1 em {{color: {BERRY}; font-style: italic;}}
.hero p {{color: {MUTED}; font-size: 1.15rem; max-width: 520px; margin: 0;}}
.stat {{background: {MILK}; border: 1px solid {SAND}; border-radius: 18px; padding: 20px 22px;}}
.stat .v {{font-family: 'Fraunces', Georgia, serif; font-size: 2.1rem; font-weight: 700; line-height: 1.1; white-space: nowrap;}}
.stat .l {{color: {MUTED}; font-size: .9rem; margin-top: 4px;}}
.result {{background: {COCOA}; border-radius: 24px; padding: 28px 32px;}}
.result .t {{color: #D9C7AE; font-size: .95rem;}}
.result .big {{font-family: 'Fraunces', Georgia, serif; font-size: 3.8rem; font-weight: 700; color: #F4C77B; line-height: 1.05; margin: 4px 0;}}
.result .s {{color: #D9C7AE; font-size: .9rem;}}
.note {{border-radius: 14px; padding: 12px 16px; background: #FFF1D6; color: #6B4A12; font-size: .92rem;}}
.dish {{font-size: 7rem; text-align: center; line-height: 1; filter: drop-shadow(0 14px 18px rgba(58,38,24,.18));}}
.blob {{background: radial-gradient(circle at 50% 45%, #F7D9A8 0%, #F3E9D6 55%, transparent 72%); border-radius: 50%; padding: 54px 0;}}
div[data-baseweb="tab-list"] {{gap: 6px;}}
.stButton button, .stDownloadButton button, [data-testid="stPageLink"] a {{border-radius: 999px;}}
[data-testid="stDataFrame"] {{border: 1px solid {SAND}; border-radius: 14px;}}
[data-testid="stTopNav"]::before {{content: "🍨  SALES STUDIO"; align-self: center; font-weight: 700; letter-spacing: .14em; font-size: .95rem; color: {COCOA}; margin-right: 36px; white-space: nowrap;}}
[data-testid="stTopNav"] {{margin-left: 3vw; margin-right: auto;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
@st.cache_resource(show_spinner='Loading the model…')
def load_bundle():
    path = HERE / 'model.joblib'
    if path.exists():
        try:
            b = joblib.load(path)
            if b.get('sklearn_version') == sklearn.__version__:
                return b
        except Exception:
            pass
    b = train()                       # (re)build the model from the cleaned data if the saved file does not fit this machine
    try:
        joblib.dump(b, path)
    except Exception:
        pass
    return b

@st.cache_data(show_spinner=False)
def load_train():
    d = pd.read_csv(DATA / 'blaban_train_cleaned.csv', parse_dates=['Date_Time'])
    d['Month'] = d['Date_Time'].dt.month_name()
    d['Weekday'] = d['Date_Time'].dt.day_name()
    d['Gross_Amount'] = d['Unit_Price'] * d['Quantity']
    d['Discount'] = (d['Discount_Rate'] * 100).round().astype(int).astype(str) + '%'
    d['Membership_Status'] = d['Membership_Status'].fillna('Unknown')
    return d

@st.cache_data(show_spinner=False)
def load_holdout():
    return holdout(load_bundle())

def predict(price, qty, disc):
    df = pd.DataFrame({'Unit_Price': np.atleast_1d(price).astype(float), 'Quantity': np.atleast_1d(qty).astype(float),
                       'Discount_Rate': np.atleast_1d(disc).astype(float)})
    b = load_bundle()
    return b['model'].predict(make_features(df, b['art']))


def formula(price, qty, disc):
    return np.asarray(price) * np.asarray(qty) * (1 + TAX - np.asarray(disc))

def stat(col, value, label, color=COCOA):
    col.markdown(f'<div class="stat"><div class="v" style="color:{color}">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)

def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), font=dict(family='DM Sans, sans-serif', size=14, color=COCOA),
                      plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', title_font=dict(family='Fraunces, serif', size=18, color=COCOA),
                      legend=dict(orientation='h', y=-0.18))
    fig.update_xaxes(gridcolor=SAND, zeroline=False); fig.update_yaxes(gridcolor=SAND, zeroline=False)
    return fig

def show(fig, h=380):
    st.plotly_chart(style(fig, h), width='stretch', config={'displayModeBar': False})

def title(text, sub=None):
    st.title(text)
    if sub: st.caption(sub)


# ---------------------------------------------------------------- pages
def page_home():
    m = load_bundle()['metrics']
    a, b = st.columns([1.25, 1], vertical_alignment='center')
    with a:
        st.markdown("""<div class="hero"><div class="eyebrow">B.Laban Sales Studio</div>
        <h1>What will this order <em>total?</em></h1><p>Price, quantity, discount. Get the bill in one click.</p></div>""", unsafe_allow_html=True)
        c = st.columns([1, 1, 1.4])
        if c[0].button('Predict an order', type='primary', icon=':material/arrow_forward:', use_container_width=True): st.switch_page(P_PREDICT)
        if c[1].button('Explore data', icon=':material/bar_chart:', use_container_width=True): st.switch_page(P_EXPLORE)
    with b:
        st.markdown('<div class="blob"><div class="dish">🍨</div></div>', unsafe_allow_html=True)
    st.write('')
    c = st.columns(4)
    stat(c[0], f"{m['MAE']:.2f}", 'MAE', BERRY); stat(c[1], f"{m['RMSE']:.2f}", 'RMSE', CARAMEL)
    stat(c[2], f"{m['R2']:.5f}", 'R² on unseen orders', PISTA); stat(c[3], f"{m['n_test']:,}", 'orders tested', COCOA)
    st.write('')
    c = st.columns(3)
    for col, (page, ic, t, d) in zip(c, [(P_MODELS, ':material/science:', 'Model lab', '7 models compared'),
                                         (P_BATCH, ':material/upload_file:', 'Batch', 'Upload a CSV of orders'),
                                         (P_EXPLORE, ':material/insights:', 'Explorer', '7,000 orders, filterable')]):
        with col.container(border=True):
            st.markdown(f'**{t}**<br><span style="color:{MUTED}">{d}</span>', unsafe_allow_html=True)
            st.page_link(page, label='Open', icon=ic)


def page_predict():
    title('Predict an order')
    m = load_bundle()['metrics']
    left, right = st.columns([1, 1.2], gap='large')
    with left:
        with st.container(border=True):
            price = st.number_input('Unit price', min_value=1.0, max_value=500.0, value=110.0, step=0.5)
            qty = st.slider('Quantity', 1, 20, 6)
            disc_label = st.select_slider('Discount', options=['0%', '5%', '10%', '15%'], value='0%')
    disc = int(disc_label.strip('%')) / 100
    gross = price * qty
    pred = float(predict(price, qty, disc)[0]); exact = float(formula(price, qty, disc))
    with right:
        st.markdown(f"""<div class="result"><div class="t">Predicted total</div><div class="big">{pred:,.2f}</div>
        <div class="s">Exact formula {exact:,.2f} · difference {pred - exact:+.2f}</div></div>""", unsafe_allow_html=True)
        st.write('')
        if (qty > m['qty_range'][1]) or (price < m['price_range'][0]) or (price > m['price_range'][1]) or (gross > m['train_max_gross']):
            st.markdown('<div class="note">Outside the trained range (price 40–180, quantity 1–11). The model may under-predict; trust the exact formula.</div>', unsafe_allow_html=True)
            st.write('')
        c = st.columns(3)
        stat(c[0], f'{gross:,.2f}', 'Gross', CARAMEL); stat(c[1], f'+{gross * TAX:,.2f}', 'Tax 14%', PISTA); stat(c[2], (f'−{gross * disc:,.2f}' if disc else '0.00'), f'Discount {disc_label}', BERRY)
    st.write('')
    t1, t2 = st.tabs(['Bill breakdown', 'Quantity what-if'])
    with t1:
        fig = go.Figure(go.Waterfall(x=['Gross', 'Tax', 'Discount', 'Total'], measure=['absolute', 'relative', 'relative', 'total'],
                                     y=[gross, gross * TAX, -gross * disc, 0], text=[f'{gross:,.0f}', f'+{gross * TAX:,.0f}', f'−{gross * disc:,.0f}', f'{exact:,.0f}'], textposition='outside',
                                     increasing=dict(marker_color=PISTA), decreasing=dict(marker_color=BERRY), totals=dict(marker_color=COCOA), connector=dict(line=dict(color=GREY))))
        fig.update_layout(showlegend=False); show(fig, 340)
    with t2:
        qs = np.arange(1, 12); fig = go.Figure()
        for d, col in zip([0, .05, .10, .15], [GREY, CARAMEL, PISTA, BERRY]):
            fig.add_trace(go.Scatter(x=qs, y=predict(np.full(len(qs), price), qs, np.full(len(qs), d)), mode='lines+markers', name=f'{int(d * 100)}%', line=dict(color=col, width=3)))
        fig.update_layout(xaxis_title='Quantity', yaxis_title='Predicted total'); show(fig, 340)


def page_explorer():
    title('Explore the data')
    d = load_train()
    f = st.columns(4)
    br = f[0].multiselect('Branch', sorted(d.Branch.unique()))
    pr = f[1].multiselect('Product', sorted(d.Product_Name.unique()))
    mb = f[2].multiselect('Membership', sorted(d.Membership_Status.unique()))
    ds = f[3].multiselect('Discount', ['0%', '5%', '10%', '15%'])
    x = d
    if br: x = x[x.Branch.isin(br)]
    if pr: x = x[x.Product_Name.isin(pr)]
    if mb: x = x[x.Membership_Status.isin(mb)]
    if ds: x = x[x.Discount.isin(ds)]
    if x.empty:
        st.warning('No orders match these filters.'); return
    c = st.columns(4)
    stat(c[0], f'{len(x):,}', 'orders', BERRY); stat(c[1], f'{x.Total_Sales.mean():,.1f}', 'average total', CARAMEL)
    stat(c[2], f'{x.Total_Sales.sum():,.0f}', 'total sales', PISTA); stat(c[3], f'{x.Quantity.mean():.2f}', 'average quantity', COCOA)
    st.write('')
    t = st.tabs(['Spending', 'Discounts', 'Branch & product', 'Time', 'Drivers'])
    with t[0]:
        a, b = st.columns(2)
        fig = px.histogram(x, x='Total_Sales', nbins=40, color_discrete_sequence=[CARAMEL], title='Total_Sales distribution'); fig.update_layout(bargap=.04)
        with a: show(fig)
        fig = px.box(x, x='Size', y='Total_Sales', color='Size', category_orders={'Size': ['Small', 'Medium', 'Large']}, color_discrete_sequence=[BERRY, CARAMEL, PISTA], title='By size')
        fig.update_layout(showlegend=False)
        with b: show(fig)
    with t[1]:
        g = x.groupby('Discount').agg(avg_sales=('Total_Sales', 'mean'), avg_qty=('Quantity', 'mean')).reindex(['0%', '5%', '10%', '15%']).dropna().reset_index()
        a, b = st.columns(2)
        fig = px.bar(g, x='Discount', y='avg_sales', text=g.avg_sales.round(0), color_discrete_sequence=[BERRY], title='Average total'); fig.update_traces(textposition='outside')
        with a: show(fig)
        fig = px.bar(g, x='Discount', y='avg_qty', text=g.avg_qty.round(2), color_discrete_sequence=[CARAMEL], title='Average quantity'); fig.update_traces(textposition='outside')
        with b: show(fig)
        st.caption('Discounts lower the bill but do not raise the quantity.')
    with t[2]:
        a, b = st.columns(2)
        g1 = x.groupby('Branch').Total_Sales.mean().sort_values().reset_index()
        with a: show(px.bar(g1, x='Total_Sales', y='Branch', orientation='h', color_discrete_sequence=[PISTA], title='Average total by branch'), 400)
        g2 = x.groupby('Product_Name').Total_Sales.mean().sort_values().reset_index()
        with b: show(px.bar(g2, x='Total_Sales', y='Product_Name', orientation='h', color_discrete_sequence=[BERRY], title='Average total by product'), 400)
    with t[3]:
        a, b = st.columns(2)
        g = x.groupby('Month').Total_Sales.sum().reindex(['January', 'February', 'March', 'April']).dropna().reset_index()
        with a: show(px.bar(g, x='Month', y='Total_Sales', color_discrete_sequence=[CARAMEL], title='Sales by month'))
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        g = x.groupby('Weekday').Total_Sales.mean().reindex(days).reset_index()
        with b: show(px.bar(g, x='Weekday', y='Total_Sales', color_discrete_sequence=[PISTA], title='Average total by weekday'))
        st.caption('April covers only 14 days.')
    with t[4]:
        a, b = st.columns(2)
        s = x.sample(min(len(x), 1800), random_state=1)
        fig = px.scatter(s, x='Gross_Amount', y='Total_Sales', color='Discount', opacity=.7, color_discrete_map={'0%': GREY, '5%': CARAMEL, '10%': PISTA, '15%': BERRY},
                         category_orders={'Discount': ['0%', '5%', '10%', '15%']}, title='Gross amount vs total')
        with a: show(fig, 420)
        num = x[['Unit_Price', 'Quantity', 'Discount_Rate', 'Customer_Age', 'Delivery_Time_Min', 'Delivery_Distance_KM', 'Temperature_Celsius', 'Humidity_Percent', 'Store_Rating', 'Hour_of_Day', 'Gross_Amount', 'Total_Sales']]
        corr = num.corr()['Total_Sales'].drop('Total_Sales').sort_values()
        fig = px.bar(x=corr.values, y=corr.index, orientation='h', color=corr.values, color_continuous_scale=[[0, CARAMEL], [.5, SAND], [1, BERRY]], range_color=[-1, 1], title='Correlation with total')
        fig.update_layout(coloraxis_showscale=False, yaxis_title='', xaxis_title='')
        with b: show(fig, 420)


def page_models():
    title('Model lab')
    m = load_bundle()['metrics']
    t = st.tabs(['Compare', 'Tuning', 'Final test', 'Drivers'])
    with t[0]:
        d = CV[CV.Model != 'Baseline (mean)'].copy()
        fig = go.Figure(go.Bar(y=d.Model, x=d['CV RMSE'], orientation='h', marker_color=[BERRY] + [CARAMEL] * 5 + [GREY] * 2, text=d['CV RMSE'].round(2), textposition='outside'))
        fig.update_layout(title='Cross-validation RMSE (lower is better)', yaxis=dict(autorange='reversed'), xaxis_range=[0, 25]); show(fig, 420)
        st.dataframe(CV.style.format({'CV MAE': '{:.3f}', 'CV MSE': '{:.2f}', 'CV RMSE': '{:.3f}', 'CV R²': '{:.5f}', 'Train RMSE': '{:.3f}'}).highlight_min(subset=['CV RMSE'], color='#F6D5DC'), hide_index=True, width='stretch')
    with t[1]:
        a, b = st.columns([1, 1.1])
        a.dataframe(GRID, hide_index=True, width='stretch')
        fig = go.Figure()
        fig.add_bar(x=TUNING.Model, y=TUNING['RMSE before'], name='Before', marker_color=GREY, text=TUNING['RMSE before'].round(2), textposition='outside')
        fig.add_bar(x=TUNING.Model, y=TUNING['RMSE after'], name='After', marker_color=BERRY, text=TUNING['RMSE after'].round(2), textposition='outside')
        fig.update_layout(title='CV RMSE before and after tuning', barmode='group', yaxis_range=[0, 8])
        with b: show(fig)
    with t[2]:
        h = load_holdout()
        c = st.columns(4)
        stat(c[0], f"{m['MAE']:.2f}", 'MAE', BERRY); stat(c[1], f"{m['MSE']:.2f}", 'MSE', CARAMEL); stat(c[2], f"{m['RMSE']:.2f}", 'RMSE', PISTA); stat(c[3], f"{m['R2']:.5f}", 'R²', COCOA)
        st.write('')
        a, b = st.columns(2)
        fig = px.scatter(h, x='Total_Sales', y='Predicted', opacity=.55, color_discrete_sequence=[CARAMEL], title='Actual vs predicted', labels={'Total_Sales': 'Actual'})
        lo, hi = float(h.Total_Sales.min()), float(h.Total_Sales.max()); fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', line=dict(color=BERRY, dash='dash'), name='perfect'))
        with a: show(fig, 400)
        res = h.Total_Sales - h.Predicted
        fig = px.histogram(res, nbins=50, color_discrete_sequence=[PISTA], title='Residuals'); fig.update_layout(showlegend=False, xaxis_title='')
        with b: show(fig, 400)
    with t[3]:
        b = load_bundle(); imp = pd.Series(b['model'].feature_importances_, index=b['features']).sort_values()
        a, c = st.columns([1.2, 1])
        with a: show(px.bar(x=imp.values, y=imp.index, orientation='h', color_discrete_sequence=[BERRY], title='Feature importance', labels={'x': '', 'y': ''}), 330)
        with c:
            st.markdown('##### Good to know')
            st.markdown('- Total ≈ price × quantity × (1.14 − discount)\n- Linear models underfit this product of features\n- High R² means the formula is recovered, not that behaviour is predictable\n- Trees cannot go beyond the range they saw')


def page_batch():
    title('Batch predictions')
    t = st.tabs(['Your orders', 'Project predictions'])
    with t[0]:
        tpl = pd.DataFrame({'Unit_Price': [110.0, 75.5, 150.0], 'Quantity': [6, 3, 9], 'Discount_Rate': [0.0, 0.10, 0.15]})
        c = st.columns([3, 1], vertical_alignment='bottom')
        up = c[0].file_uploader('CSV with Unit_Price, Quantity, Discount_Rate', type='csv')
        c[1].download_button('Template', tpl.to_csv(index=False).encode(), 'orders_template.csv', 'text/csv', icon=':material/download:')
        if up is not None:
            try:
                df = pd.read_csv(up)
                need = ['Unit_Price', 'Quantity', 'Discount_Rate']
                miss = [c for c in need if c not in df.columns]
                if miss:
                    st.error(f'Missing column(s): {", ".join(miss)}'); return
                for c in need: df[c] = pd.to_numeric(df[c], errors='coerce')
                bad = df[need].isna().any(axis=1) | (df.Unit_Price <= 0) | (df.Quantity <= 0)
                if bad.any(): st.warning(f'{int(bad.sum())} invalid row(s) skipped.')
                ok = df[~bad].copy()
                if ok.empty:
                    st.error('No valid rows.'); return
                if ok.Discount_Rate.max() > 1: ok['Discount_Rate'] = ok.Discount_Rate / 100
                ok['Predicted_Total_Sales'] = predict(ok.Unit_Price, ok.Quantity, ok.Discount_Rate).round(2)
                ok['Exact_Formula'] = formula(ok.Unit_Price, ok.Quantity, ok.Discount_Rate).round(2)
                ok['Difference'] = (ok.Predicted_Total_Sales - ok.Exact_Formula).round(2)
                m = load_bundle()['metrics']
                far = ((ok.Quantity > m['qty_range'][1]) | (ok.Unit_Price > m['price_range'][1]) | (ok.Unit_Price < m['price_range'][0])).sum()
                if far: st.markdown(f'<div class="note">{int(far)} row(s) are outside the trained range; the model may under-predict them.</div>', unsafe_allow_html=True)
                c = st.columns(3); stat(c[0], f'{len(ok):,}', 'orders', BERRY); stat(c[1], f'{ok.Predicted_Total_Sales.sum():,.0f}', 'predicted sales', CARAMEL); stat(c[2], f'{ok.Difference.abs().mean():.2f}', 'avg gap to formula', PISTA)
                st.write('')
                st.dataframe(ok, hide_index=True, width='stretch')
                st.download_button('Download predictions', ok.to_csv(index=False).encode(), 'blaban_predictions.csv', 'text/csv', icon=':material/download:')
            except Exception as e:
                st.error(f'Could not read that file: {e}')
    with t[1]:
        u = pd.read_csv(DATA / 'blaban_unseen_predictions.csv'); s = u.Predicted_Total_Sales
        c = st.columns(4)
        stat(c[0], f'{len(u):,}', 'transactions', BERRY); stat(c[1], f'{s.mean():,.2f}', 'mean', CARAMEL); stat(c[2], f'{s.min():,.2f}', 'min', PISTA); stat(c[3], f'{s.max():,.2f}', 'max', COCOA)
        st.write('')
        show(px.histogram(u, x='Predicted_Total_Sales', nbins=40, color_discrete_sequence=[CARAMEL], title='Predicted totals for blaban_test.csv'), 320)
        q = st.text_input('Find a Transaction_ID')
        v = u[u.Transaction_ID.astype(str).str.contains(q.strip(), case=False, regex=False)] if q.strip() else u
        st.dataframe(v, hide_index=True, width='stretch', height=280)
        st.download_button('Download', u.to_csv(index=False).encode(), 'blaban_unseen_predictions.csv', 'text/csv', icon=':material/download:')


P_HOME = st.Page(page_home, title='Home', icon=':material/home:', default=True)
P_PREDICT = st.Page(page_predict, title='Predict', icon=':material/calculate:', url_path='predict')
P_EXPLORE = st.Page(page_explorer, title='Explore', icon=':material/bar_chart:', url_path='explore')
P_MODELS = st.Page(page_models, title='Models', icon=':material/science:', url_path='models')
P_BATCH = st.Page(page_batch, title='Batch', icon=':material/upload_file:', url_path='batch')
st.navigation([P_HOME, P_PREDICT, P_EXPLORE, P_MODELS, P_BATCH], position='top').run()
