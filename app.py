import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="🚗 Car Price Predictor",
    page_icon="🚘",
    layout="centered"
)

# ===============================
# LOAD DATA
# ===============================
car_data = pd.read_csv('Cleaned_Car_data.csv')  # replace with your dataset

# ===============================
# TRAINING PIPELINE
# ===============================
X = car_data.drop(columns=['Price'])
y = car_data['Price']

ohe = OneHotEncoder()
ohe.fit(X[['name', 'company', 'fuel_type']])

column_trans = make_column_transformer(
    (OneHotEncoder(categories=ohe.categories_), ['name', 'company', 'fuel_type']),
    remainder='passthrough'
)

pipe = make_pipeline(column_trans, LinearRegression())
pipe.fit(X, y)

# ===============================
# CUSTOM STYLING
# ===============================
st.markdown("""
    <style>
        /* App Background */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(145deg, #101820, #1B2735);
            color: #EAEAEA;
        }

        h1 {
            text-align: center;
            color: #00FFD1;
            font-family: 'Poppins', sans-serif;
            font-weight: 800;
            letter-spacing: 1px;
            margin-top: -10px;
            text-shadow: 0px 0px 20px rgba(0,255,209,0.6);
        }

        .stSelectbox label, .stNumberInput label {
            color: #FFD369 !important;
            font-size: 1.05rem !important;
        }

        .stSelectbox div[data-baseweb="select"] {
            background-color: #1F2A38;
            color: white;
            border-radius: 8px;
            border: 1px solid #00FFD1;
        }

        .stNumberInput input {
            background-color: #1F2A38;
            color: white;
            border-radius: 8px;
            border: 1px solid #00FFD1;
        }

        div.stButton > button {
            background: linear-gradient(90deg, #00FFD1, #00BFFF);
            color: #000;
            border: none;
            padding: 0.7rem 2rem;
            border-radius: 10px;
            font-size: 1.1rem;
            font-weight: 700;
            width: 100%;
            transition: 0.3s ease;
        }

        div.stButton > button:hover {
            background: linear-gradient(90deg, #00BFFF, #00FFD1);
            transform: scale(1.03);
        }

        .result-box {
            background: rgba(15, 25, 35, 0.8);
            border: 2px solid #00FFD1;
            border-radius: 15px;
            padding: 1.5rem;
            text-align: center;
            margin-top: 1.5rem;
            color: #FFD369;
            font-size: 1.3rem;
            font-weight: 600;
            box-shadow: 0 0 25px rgba(0,255,209,0.2);
        }

        .price-value {
            font-size: 2.5rem;
            color: #00FFD1;
            font-weight: bold;
            text-shadow: 0 0 15px rgba(0,255,209,0.7);
        }

        footer {
            text-align: center;
            color: grey;
            margin-top: 2rem;
            font-size: 0.9rem;
        }
    </style>
""", unsafe_allow_html=True)

# ===============================
# APP TITLE
# ===============================
st.markdown("<h1>🚗 AI Car Price Predictor</h1>", unsafe_allow_html=True)
st.write("<p style='text-align:center;'>🔮 Get instant, intelligent price predictions for any car</p>", unsafe_allow_html=True)

# ===============================
# USER INPUTS WITH PLACEHOLDERS
# ===============================
st.markdown("### 🧩 Enter Car Details Below")

col1, col2 = st.columns(2)
with col1:
    company = st.selectbox("Car Company", ['-- Select Company --'] + sorted(car_data['company'].unique()))
with col2:
    if company == '-- Select Company --':
        model = st.selectbox("Car Model", ['-- Select Model --'])
    else:
        filtered = car_data[car_data['company'] == company]
        model = st.selectbox("Car Model", ['-- Select Model --'] + sorted(filtered['name'].unique()))

col3, col4 = st.columns(2)
with col3:
    year = st.selectbox("Year of Purchase", ['-- Select Year --'] + sorted(car_data['year'].unique(), reverse=True))
with col4:
    fuel = st.selectbox("Fuel Type", ['-- Select Fuel --'] + sorted(car_data['fuel_type'].unique()))

kms = st.number_input("Kilometers Driven", min_value=0, step=500, format="%d")

# ===============================
# PREDICTION
# ===============================
if st.button("💰 Predict Price"):
    if ('-- Select' in [company, model, year, fuel]):
        st.warning("⚠️ Please fill in all details first!")
    else:
        data = pd.DataFrame([[model, company, year, kms, fuel]],
                            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'])
        predicted_price = int(pipe.predict(data)[0])

        st.markdown(f"""
            <div class='result-box'>
                🚙 Estimated Price:<br>
                <span class='price-value'>₹ {predicted_price:,} INR</span>
            </div>
        """, unsafe_allow_html=True)
        st.balloons()

# ===============================
# FOOTER
# ===============================
st.markdown("<footer>Made with ❤️ using Streamlit | Designed by Ankan 🚘</footer>", unsafe_allow_html=True)
