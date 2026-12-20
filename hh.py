import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ML Сервис", layout="wide")


class DummyModel:

    def __init__(self, constant_value=42.5):
        self.constant_value = constant_value

    def predict(self, X):
        return np.full(shape=(len(X),), fill_value=self.constant_value)


@st.cache_resource
def get_model():
    return DummyModel(constant_value=42.5)


model = get_model()

page = st.sidebar.radio(
    "Навигация",
    [
        "1. О датасете и модели",
        "2. Получение предсказания",
        "3. Загрузка файла",
        "4. Предсказание модели",
    ],
)

if page == "1. О датасете и модели":
    st.title("Информация о датасете и модели")
    st.info(f"Константная модель-заглушка. Возвращает: {model.constant_value}")

    rows = [
        (10.5, 0, 120),
        (22.1, 1, 340),
        (15.0, 0, 210),
    ]
    sample_data = pd.DataFrame.from_records(
        rows, columns=["feature_1", "feature_2", "feature_3"]
    )
    st.dataframe(sample_data, use_container_width=True)

elif page == "2. Получение предсказания":
    st.title("Получение одиночного предсказания")
    with st.form("single_prediction_form"):
        f1 = st.number_input("Признак 1 (feature_1)", value=15.0)
        f2 = st.selectbox("Признак 2 (feature_2)", options=[0, 1])
        f3 = st.slider(
            "Признак 3 (feature_3)", min_value=0, max_value=500, value=150
        )
        submitted = st.form_submit_button("Рассчитать")

    if submitted:
        prediction = model.predict(np.array([[f1, f2, f3]]))[0]
        st.success(f"Результат: {prediction}")

elif page == "3. Загрузка файла":
    st.title("Загрузка файла")
    uploaded_file = st.file_uploader("Выберите CSV-файл", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head(), use_container_width=True)
        st.session_state["uploaded_df"] = df
        st.success("Файл загружен! Перейдите на 4-ю вкладку слева.")

elif page == "4. Предсказание модели":
    st.title("Предсказание модели")
    if "uploaded_df" not in st.session_state:
        st.warning("Сначала загрузите файл на 3-й вкладке.")
    else:
        df = st.session_state["uploaded_df"].copy()
        df["prediction"] = model.predict(df)
        st.dataframe(df, use_container_width=True)
        csv_result = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Скачать CSV", csv_result, "predictions.csv", "text/csv"
        )
