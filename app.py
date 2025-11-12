import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the trained model
model = joblib.load("house_price_model.joblib")

# Custom CSS for modern UI
st.markdown("""
    <style>
        .main {
            background: linear-gradient(135deg, #cceeff, #ffffff);
        }
        .title {
            font-size: 40px;
            font-weight: bold;
            text-align: center;
            color: #003366;
            margin-bottom: 20px;
        }
        .result {
            padding: 20px;
            border-radius: 10px;
            background-color: #c9ffd5;
            font-size: 26px;
            font-weight: bold;
            text-align: center;
            color: #145a32;
            border-left: 6px solid #22bb33;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🏡 House Price Prediction</div>', unsafe_allow_html=True)
st.write("Predict the price of a home in Seattle with a sprinkle of AI power! ☁️✨")

# Input form layout
col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input("Bedrooms", 1, 10, 3)
    bathrooms = st.number_input("Bathrooms", 1.0, 10.0, 2.0, step=0.5)
    sqft_living = st.number_input("Living Area (sqft)", 200, 10000, 2500)
    sqft_lot = st.number_input("Lot Size (sqft)", 500, 70000, 5000)
    floors = st.number_input("Floors", 1, 4, 2)

with col2:
    waterfront = st.selectbox("Waterfront (0 = No, 1 = Yes)", [0, 1])
    view = st.slider("View Quality (0 = Bad, 4 = Excellent)", 0, 4, 1)
    condition = st.slider("Condition (1 = Poor, 5 = Excellent)", 1, 5, 3)
    sqft_above = st.number_input("Sqft Above Ground", 200, 10000, 2000)
    sqft_basement = st.number_input("Basement Area (sqft)", 0, 5000, 500)

# Extra fields
yr_built = st.number_input("Year Built", 1900, 2025, 1990)
yr_renovated = st.number_input("Year Renovated (0 = Never)", 0, 2025, 0)

city = st.selectbox("City", ["Seattle", "Redmond", "Bellevue", "Renton", "Kirkland"])
statezip = st.selectbox("StateZip", ["WA 98103", "WA 98052", "WA 98004", "WA 98006"])


# Prediction button
if st.button("Predict Price"):
    with st.spinner("Crunching numbers... AI thinking! 🤖💭"):

        current_year = 2025
        total_sqft = sqft_living + sqft_basement
        house_age = current_year - yr_built
        renovation_age = current_year - yr_renovated if yr_renovated > 0 else house_age

        input_data = pd.DataFrame([{
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": waterfront,
            "view": view,
            "condition": condition,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "total_sqft": total_sqft,
            "house_age": house_age,
            "renovation_age": renovation_age,
            "city": city,
            "statezip": statezip
        }])

        price_usd = model.predict(input_data)[0]
        price_inr = price_usd * 83.50

        st.markdown(f"""
            <div class="result">
                Estimated Price:<br>
                USD ${price_usd:,.2f}<br>
                INR ₹{price_inr:,.2f}
            </div>
        """, unsafe_allow_html=True)


        st.subheader("📊 Model Insights")

        # PRICE DISTRIBUTION
        try:
            data = pd.read_csv("data.csv")
            fig2, ax2 = plt.subplots()
            ax2.hist(data["price"], bins=40)
            ax2.set_title("House Price Distribution in Seattle")
            ax2.set_xlabel("Price (USD)")
            ax2.set_ylabel("Frequency")
            st.pyplot(fig2)
        except:
            st.warning("data.csv not found. Price distribution cannot be shown.")
