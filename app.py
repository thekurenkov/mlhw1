from pathlib import Path
import pickle

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Оценка цены автомобиля")
st.title("Оценка цены автомобиля")


@st.cache_resource
def load_model():
    with (ROOT / "ridge_ohe.pickle").open("rb") as f:
        return pickle.load(f)


@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / "eda_data.csv")


if not (ROOT / "ridge_ohe.pickle").is_file():
    st.error("Не найден ridge_ohe.pickle. Запусти ячейку экспорта в ноутбуке.")
    st.stop()

model = load_model()
preprocess = model.named_steps["preprocess"]
transformers = {name: (trans, cols) for name, trans, cols in preprocess.transformers_}
_, num_cols = transformers["num"]
encoder, cat_cols = transformers["cat"]

numeric_fields = {
    "year": ("Год выпуска", 2015, 1),
    "km_driven": ("Пробег, км", 60_000, 1_000),
    "mileage": ("Топливная экономичность (число из датасета)", 20.0, 0.1),
    "engine": ("Объём двигателя, см³", 1_248, 1),
    "max_power": ("Мощность, bhp", 80.0, 0.1),
}
category_labels = {
    "fuel": "Тип топлива",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Категория владельца",
    "seats": "Количество мест",
}

tab_predict, tab_eda, tab_weights = st.tabs(["Прогноз", "EDA", "Коэффициенты"])

with tab_predict:
    st.caption("Заполни характеристики одного автомобиля.")
    with st.form("car_form"):
        car = {}
        for col in num_cols:
            label, default, step = numeric_fields.get(col, (col, 0.0, 0.1))
            car[col] = st.number_input(
                label,
                min_value=type(default)(0),
                value=default,
                step=step,
                key=f"num_{col}",
            )
        for col, categories in zip(cat_cols, encoder.categories_):
            car[col] = st.selectbox(
                category_labels.get(col, col), categories.tolist(), key=f"cat_{col}"
            )
        submitted = st.form_submit_button("Предсказать цену")

    if submitted:
        car_df = pd.DataFrame([car], columns=model.feature_names_in_)
        price = model.predict(car_df)[0]
        st.metric("Предсказанная цена", f"{price:,.0f}".replace(",", " "))
        st.caption("Цена указана в тех же единицах, что и в исходных данных.")

with tab_eda:
    if not (ROOT / "eda_data.csv").is_file():
        st.info("Чтобы показать графики, создай eda_data.csv из ноутбука.")
    else:
        eda = load_eda()
        st.subheader("Распределение цен в обучающей выборке")
        focus = st.checkbox("Показать цены только до 99-го перцентиля")
        prices = eda[["selling_price"]].dropna()
        if focus:
            threshold = prices["selling_price"].quantile(0.99)
            shown = prices[prices["selling_price"] <= threshold]
            st.caption(
                f"Граница: {threshold:,.0f}. "
                f"Не показано автомобилей: {len(prices) - len(shown)}."
            )
        else:
            shown = prices
        price_bin = alt.Bin(maxbins=30)
        hist = (
            alt.Chart(shown)
            .mark_bar()
            .encode(
                x=alt.X(
                    "selling_price:Q",
                    bin=price_bin,
                    title="Цена автомобиля",
                    axis=alt.Axis(format="~s"),
                ),
                y=alt.Y("count():Q", title="Количество автомобилей"),
                tooltip=[
                    alt.Tooltip("selling_price:Q", bin=price_bin, title="Интервал цен"),
                    alt.Tooltip("count():Q", title="Автомобилей"),
                ],
            )
        )
        st.altair_chart(hist)

        st.subheader("Медианная цена по типу топлива")
        st.bar_chart(eda.groupby("fuel")["selling_price"].median())

        st.subheader("Мощность двигателя и цена")
        st.scatter_chart(eda, x="max_power", y="selling_price", color="fuel")

with tab_weights:
    weights = pd.DataFrame(
        {
            "feature": preprocess.get_feature_names_out(),
            "coefficient": model.named_steps["ridge"].coef_,
        }
    )
    top = weights.loc[weights["coefficient"].abs().nlargest(15).index]
    st.subheader("15 крупнейших коэффициентов по модулю")
    st.bar_chart(top, x="feature", y="coefficient", horizontal=True)
    st.dataframe(weights, hide_index=True)
