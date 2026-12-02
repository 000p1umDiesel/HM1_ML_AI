import os
import re
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Настройки

st.set_page_config(page_title="Цены на авто", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pickle")
TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)

# колонки, которые должны быть в загружаемом CSV
REQUIRED_COLUMNS = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]

NUM_COLS_EDA = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "max_torque_rpm",
    "seats",
    "selling_price",
]

FUELS = ["Diesel", "Petrol", "CNG", "LPG"]
SELLERS = ["Individual", "Dealer", "Trustmark Dealer"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNERS = [
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
    "Test Drive Car",
]
SEATS = [2, 4, 5, 6, 7, 8, 9, 10, 14]

CAT_COLS = ["transmission", "fuel", "seller_type", "owner"]

POS_COLOR, NEG_COLOR = "#d62728", "#1f77b4"
# контрастная палитра, различимая и при дальтонизме
CAT_PALETTE = px.colors.qualitative.Safe

# Предобработка данных (как в ноутбуке)


def parse_number(series):
    # '23.4 kmpl' -> 23.4, '1248 CC' -> 1248
    return pd.to_numeric(series.astype(str).str.split().str[0], errors="coerce")


def parse_torque(s):
    # Строка torque -> (момент в Nm, обороты)
    if pd.isna(s):
        return np.nan, np.nan
    s = str(s).lower().replace(",", "")
    s = re.sub(r"\+/-\s*\d+", "", s)
    nums = re.findall(r"\d+\.?\d*", s)
    if len(nums) == 0:
        return np.nan, np.nan
    torque = float(nums[0])
    if "kgm" in s and "nm" not in s and torque < 100:
        torque = torque * 9.8
    rpm = float(nums[-1]) if len(nums) > 1 else np.nan
    return torque, rpm


def clean_data(df, plausible=None):
    # Парсим строковые признаки в числа, ошибочные значения -> NaN
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = parse_number(df[col])
    df["km_driven"] = pd.to_numeric(df["km_driven"], errors="coerce")
    # если max_torque_rpm уже есть отдельной колонкой — torque считаем числом,
    # иначе парсим исходную строку вида '190Nm@ 2000rpm'
    if "max_torque_rpm" in df.columns:
        df["torque"] = pd.to_numeric(df["torque"], errors="coerce")
        df["max_torque_rpm"] = pd.to_numeric(df["max_torque_rpm"], errors="coerce")
    else:
        parsed = df["torque"].apply(parse_torque)
        df["torque"] = parsed.str[0]
        df["max_torque_rpm"] = parsed.str[1]
    if plausible is not None:
        for col, (low, high) in plausible.items():
            df.loc[(df[col] < low) | (df[col] > high), col] = np.nan
    return df


def add_features(X):
    X = X.copy()
    X["age2"] = (2021 - X["year"]) ** 2
    X["log_km"] = np.log1p(X["km_driven"])
    X["power_per_liter"] = X["max_power"] / (X["engine"] / 1000)
    X["log_power"] = np.log1p(X["max_power"])
    return X


def predict(df, data):
    # Сырые данные -> предсказанная цена
    X = clean_data(df, data["plausible"])
    X["name"] = X["name"].astype(str).str.split().str[0]  # оставляем марку
    # 5 — медиана в train
    X["seats"] = pd.to_numeric(X["seats"], errors="coerce").fillna(5).astype(int)
    # пропуски заполняем медианами из train (они лежат в SimpleImputer внутри пайплайна),
    # причём ДО расчёта новых признаков — как в ноутбуке
    medians = dict(zip(data["num_features"], get_imputer(data).statistics_))
    X = X.fillna({c: medians[c] for c in X.columns if c in medians})
    X = add_features(X)
    return data["model"].predict(X[data["num_features"] + data["cat_features"]])


# Доступ к отдельным частям пайплайна


def get_pipeline(data):
    return data["model"].regressor_


def get_preprocessor(data):
    return get_pipeline(data).named_steps["prep"]


def get_imputer(data):
    return get_preprocessor(data).named_transformers_["num"].named_steps["imputer"]


def get_ohe(data):
    return get_preprocessor(data).named_transformers_["cat"]


# Загрузка модели и данных


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner="Загружаем train-датасет…")
def load_train():
    df = pd.read_csv(TRAIN_URL)
    features = [c for c in df.columns if c != "selling_price"]
    df = df.drop_duplicates(subset=features).reset_index(drop=True)
    return clean_data(df)


# UI фронт


def fmt_price(x):
    # 1234567 -> '1 234 567 ₹'.
    return f"{x:,.0f} ₹".replace(",", " ")


def show(fig, height=450):
    # Отрисовать plotly-фигуру (тема streamlit подхватит светлый/тёмный режим)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")


def price_hist(values, title, xlabel, color):
    fig = px.histogram(
        x=values,
        nbins=50,
        marginal="box",
        title=title,
        color_discrete_sequence=[color],
    )
    fig.update_layout(xaxis_title=xlabel, yaxis_title="количество", bargap=0.05)
    return fig


# EDA


def page_eda(df_train):
    st.header("Разведочный анализ (train)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объектов (без дублей)", f"{len(df_train):,}".replace(",", " "))
    c2.metric("Медианная цена", fmt_price(df_train["selling_price"].median()))
    c3.metric("Медианный год", int(df_train["year"].median()))
    c4.metric(
        "Медианный пробег",
        f"{df_train['km_driven'].median():,.0f} км".replace(",", " "),
    )

    tab_data, tab_dist, tab_dep, tab_cat, tab_corr = st.tabs(
        ["Данные", "Распределение цены", "Зависимости", "Категории", "Корреляции"]
    )

    with tab_data:
        st.dataframe(df_train.head(50), width="stretch", hide_index=True)
        with st.expander("Описательные статистики"):
            st.dataframe(df_train.describe().T.round(2), width="stretch")

    with tab_dist:
        col1, col2 = st.columns(2)
        with col1:
            show(
                price_hist(
                    df_train["selling_price"],
                    "Распределение цены",
                    "selling_price",
                    "#1f77b4",
                )
            )
        with col2:
            show(
                price_hist(
                    np.log(df_train["selling_price"]),
                    "Распределение log(цены)",
                    "log(selling_price)",
                    "#ff7f0e",
                )
            )
        st.caption(
            "Цена сильно скошена вправо, после логарифмирования распределение близко "
            "к нормальному — поэтому модель обучается на log(цены)."
        )

    with tab_dep:
        num_x = [c for c in NUM_COLS_EDA if c != "selling_price"]
        c1, c2 = st.columns(2)
        x = c1.selectbox("Признак по оси X", num_x, index=num_x.index("max_power"))
        color = c2.selectbox("Раскрасить по", ["—", *CAT_COLS], index=2)
        fig = px.scatter(
            df_train,
            x=x,
            y="selling_price",
            color=None if color == "—" else color,
            log_y=True,
            opacity=0.5,
            color_discrete_sequence=CAT_PALETTE,
            hover_name="name",
            hover_data={"year": True, "km_driven": ":,", "selling_price": ":,"},
            title=f"Цена от {x} (лог. шкала по Y)",
        )
        fig.update_traces(marker_size=5)
        fig.update_yaxes(dtick="D2")  # на лог-оси подписываем только 1, 2, 5
        show(fig, height=520)
        st.caption("Наведите на точку, чтобы увидеть модель авто; клик по легенде скрывает группу.")

    with tab_cat:
        cat = st.selectbox("Признак", CAT_COLS)
        order = df_train.groupby(cat)["selling_price"].median().sort_values().index
        fig = px.box(
            df_train,
            x=cat,
            y="selling_price",
            color=cat,
            category_orders={cat: list(order)},
            log_y=True,
            hover_name="name",
            color_discrete_sequence=CAT_PALETTE,
            title=f"Цена по признаку {cat} (лог. шкала)",
        )
        fig.update_layout(showlegend=False)
        fig.update_yaxes(dtick="D2")
        show(fig)

    with tab_corr:
        corr = df_train[NUM_COLS_EDA].corr()
        corr = corr.mask(np.triu(np.ones_like(corr, dtype=bool), k=1))
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="equal",
            title="Корреляция Пирсона",
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False)
        col, _ = st.columns([3, 1])
        with col:
            show(fig, height=600)


# Предсказание


def predict_from_csv(data):
    st.markdown(
        "CSV в формате исходного датасета (как `cars_test.csv`), колонки: "
        + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
        + "."
    )
    file = st.file_uploader("CSV-файл", type="csv")
    if file is None:
        return

    df = pd.read_csv(file)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"В файле не хватает колонок: {', '.join(missing)}")
        return

    df["predicted_price"] = predict(df, data).round(0)

    if "selling_price" in df.columns:
        y, p = df["selling_price"], df["predicted_price"]
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        share = np.mean(np.abs(p - y) / y <= 0.1)
        c1, c2, c3 = st.columns(3)
        c1.metric("Объектов", len(df))
        c2.metric("R²", f"{r2:.3f}")
        c3.metric("Ошибка ≤ 10%", f"{share:.1%}")

        plot_df = df.assign(
            ошибка=np.where(np.abs(p - y) / y <= 0.1, "≤ 10%", "> 10%")
        )
        fig = px.scatter(
            plot_df,
            x="selling_price",
            y="predicted_price",
            color="ошибка",
            color_discrete_map={"≤ 10%": "#2ca02c", "> 10%": "#7f7f7f"},
            log_x=True,
            log_y=True,
            opacity=0.6,
            hover_name="name",
            hover_data={"selling_price": ":,", "predicted_price": ":,"},
            title="Предсказание vs факт (идеал — на диагонали)",
        )
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line=dict(dash="dash", color="grey"),
                name="y = x",
                hoverinfo="skip",
            )
        )
        col, _ = st.columns([3, 1])
        with col:
            show(fig, height=520)
    else:
        st.metric("Объектов", len(df))

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "predicted_price": st.column_config.NumberColumn(
                "predicted_price", format="%d ₹"
            ),
        },
    )
    st.download_button(
        "Скачать результат",
        df.to_csv(index=False),
        "predictions.csv",
        mime="text/csv",
        on_click="ignore",
    )


def predict_manual(data):
    brands = list(get_ohe(data).categories_[0])

    with st.form("manual"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Автомобиль**")
            name = st.selectbox("Марка", brands, index=brands.index("Maruti"))
            year = st.number_input("Год выпуска", 1980, 2021, 2015)
            km_driven = st.number_input("Пробег, км", 0, 1_000_000, 60000, step=1000)
            seats = st.selectbox("Мест", SEATS, index=SEATS.index(5))
        with col2:
            st.markdown("**Продажа**")
            fuel = st.selectbox("Топливо", FUELS)
            seller_type = st.selectbox("Продавец", SELLERS)
            transmission = st.selectbox("Коробка", TRANSMISSIONS)
            owner = st.selectbox("Владелец", OWNERS)
        with col3:
            st.markdown("**Двигатель**")
            mileage = st.number_input("Расход (mileage), км/л", 1.0, 50.0, 19.4)
            engine = st.number_input("Объём двигателя, см³", 600, 7000, 1248)
            max_power = st.number_input("Мощность, л.с.", 30.0, 600.0, 82.0)
            torque = st.number_input("Крутящий момент, Нм", 40.0, 1000.0, 160.0)
            max_torque_rpm = st.number_input(
                "Обороты макс. момента", 1000.0, 7000.0, 3000.0
            )
        submitted = st.form_submit_button(
            "Предсказать", type="primary", width="stretch"
        )

    if not submitted:
        return

    obj = pd.DataFrame(
        [
            {
                "name": name,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque": torque,
                "max_torque_rpm": max_torque_rpm,
                "seats": seats,
            }
        ]
    )
    price = predict(obj, data)[0]

    with st.container(border=True):
        st.metric(f"Предсказанная цена · {name}, {year}", fmt_price(price))


def page_predict(data):
    st.header("Предсказание цены")
    tab_manual, tab_csv = st.tabs(["Ввести вручную", "Загрузить CSV"])
    with tab_manual:
        predict_manual(data)
    with tab_csv:
        predict_from_csv(data)


# Страница: Веса модели


def page_weights(data):
    st.header("Веса (коэффициенты) модели")

    prep, ridge = get_preprocessor(data), get_pipeline(data).named_steps["model"]
    names = [
        n.split("__", 1)[1] for n in prep.get_feature_names_out()
    ]  # убираем num__/cat__

    coefs = pd.DataFrame({"feature": names, "weight": ridge.coef_})
    coefs["price_change_%"] = ((np.exp(coefs["weight"]) - 1) * 100).round(1)
    coefs = coefs.reindex(coefs["weight"].abs().sort_values(ascending=False).index)

    c1, c2, c3 = st.columns(3)
    c1.metric("Признаков после OHE", len(coefs))
    c2.metric("Свободный член", f"{ridge.intercept_:.3f}")
    c3.metric("Ненулевых весов", int((coefs["weight"].abs() > 1e-8).sum()))

    top_n = st.slider("Сколько признаков показать", 5, len(coefs), 20)
    top = coefs.head(top_n).copy()
    top["влияние"] = np.where(top["weight"] > 0, "повышает цену", "понижает цену")

    fig = px.bar(
        top,
        x="weight",
        y="feature",
        orientation="h",
        color="влияние",
        color_discrete_map={"повышает цену": POS_COLOR, "понижает цену": NEG_COLOR},
        category_orders={"feature": list(top["feature"])},
        hover_data={"weight": ":.4f", "price_change_%": ":.1f", "влияние": False},
        title=f"Топ-{top_n} признаков по |весу|",
    )
    fig.add_vline(x=0, line_color="grey", line_width=1)
    fig.update_layout(xaxis_title="вес", yaxis_title=None, legend_title=None)
    col, _ = st.columns([3, 1])
    with col:
        show(fig, height=top_n * 22 + 120)

    with st.expander("Таблица всех весов"):
        st.dataframe(
            coefs.reset_index(drop=True),
            width="stretch",
            hide_index=True,
            column_config={
                "weight": st.column_config.NumberColumn(format="%.4f"),
                "price_change_%": st.column_config.NumberColumn(
                    "изменение цены", format="%.1f%%"
                ),
            },
        )


# ======================================================================
# main
# ======================================================================

PAGES = {
    "EDA": "eda",
    "Предсказание": "predict",
    "Веса модели": "weights",
}


def main():
    if not os.path.exists(MODEL_PATH):
        st.error("Не найден файл model.pickle рядом с app.py")
        st.stop()

    data = load_model()

    with st.sidebar:
        st.title("Цены на авто")
        page = PAGES[st.radio("Раздел", list(PAGES), label_visibility="collapsed")]

    st.title("Предсказание стоимости автомобилей")

    if page == "eda":
        page_eda(load_train())
    elif page == "predict":
        page_predict(data)
    else:
        page_weights(data)


main()
