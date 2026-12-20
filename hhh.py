import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ML Сервис", layout="wide")


# --- Константная модель-заглушка ---
class DummyModel:

    def __init__(self, constant_value=42.5):
        self.constant_value = constant_value

    def predict(self, X):
        return np.full(shape=(len(X),), fill_value=self.constant_value)


@st.cache_resource
def get_model():
    return DummyModel(constant_value=42.5)


model = get_model()


# --- Функции-страницы ---
def page_info():
    st.title("📊 Информация о датасете и модели")

    st.subheader("Описание модели")
    st.info(
        "**Тип модели:** Константная заглушка (`DummyModel`)\n\n"
        f"**Алгоритм:** Всегда возвращает `{model.constant_value}` независимо от признаков."
    )

    st.subheader("Пример структуры данных")
    sample_data = pd.DataFrame({
        "feature_1": [10.5, 22.1, 15.0],
        "feature_2":,
        "feature_3":,
    })
    st.dataframe(sample_data, use_container_width=True)


def page_single_pred():
    st.title("🎯 Получение одиночного предсказания")

    with st.form("single_prediction_form"):
        f1 = st.number_input("Признак 1 (feature_1)", value=15.0)
        f2 = st.selectbox("Признак 2 (feature_2)", options=[0, 1])
        f3 = st.slider(
            "Признак 3 (feature_3)", min_value=0, max_value=500, value=150
        )
        submitted = st.form_submit_button("Рассчитать")

    if submitted:
        input_data = np.array([[f1, f2, f3]])
        prediction = model.predict(input_data)[0]
        st.success(f"Результат работы модели: **{prediction}**")


def page_upload():
    st.title("📁 Загрузка файла для пакетного предсказания")

    uploaded_file = st.file_uploader("Выберите CSV-файл с данными", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Предпросмотр загруженных данных:")
        st.dataframe(df.head(), use_container_width=True)

        st.session_state["uploaded_df"] = df
        st.success(
            "Файл загружен! Перейдите на страницу **«4. Предсказание модели»** в меню слева."
        )


def page_results():
    st.title("📈 Предсказание модели")

    if "uploaded_df" not in st.session_state:
        st.warning(
            "Сначала загрузите файл на странице **«3. Загрузка файла»**."
        )
    else:
        df = st.session_state["uploaded_df"].copy()
        df["prediction"] = model.predict(df)

        st.subheader("Таблица с результатами")
        st.dataframe(df, use_container_width=True)

        csv_result = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Скачать результаты (CSV)",
            data=csv_result,
            file_name="predictions.csv",
            mime="text/csv",
        )


# --- Навигация ---
pg = st.navigation([
    st.Page(page_info, title="1. О датасете и модели", icon="📊"),
    st.Page(page_single_pred, title="2. Получение предсказания", icon="🎯"),
    st.Page(page_upload, title="3. Загрузка файла", icon="📁"),
    st.Page(page_results, title="4. Предсказание модели", icon="📈"),
])

pg.run()

    st.subheader("Пример структуры данных")
    sample_data = pd.DataFrame({
        "feature_1": [10.5, 22.1, 15.0],
        "feature_2":,
        "feature_3":,
    })
    st.dataframe(sample_data, use_container_width=True)




import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ML Сервис", layout="wide")


# --- Константная модель-заглушка ---
class DummyModel:

    def __init__(self, constant_value=42.5):
        self.constant_value = constant_value

    def predict(self, X):
        return np.full(shape=(len(X),), fill_value=self.constant_value)


@st.cache_resource
def get_model():
    return DummyModel(constant_value=42.5)


model = get_model()

# --- Меню в боковой панели ---
page = st.sidebar.radio(
    "Навигация",
    [
        "1. О датасете и модели",
        "2. Получение предсказания",
        "3. Загрузка файла",
        "4. Предсказание модели",
    ],
)

# --- Страница 1 ---
if page == "1. О датасете и модели":
    st.title("📊 Информация о датасете и модели")

    st.subheader("Описание модели")
    st.info(
        "**Тип модели:** Константная заглушка (`DummyModel`)\n\n"
        f"**Алгоритм:** Всегда возвращает `{model.constant_value}` независимо от признаков."
    )

    st.subheader("Пример структуры данных")
    sample_data = pd.DataFrame({
        "feature_1": [10.5, 22.1, 15.0],
        "feature_2":,
        "feature_3":,
    })
    st.dataframe(sample_data, use_container_width=True)

# --- Страница 2 ---
elif page == "2. Получение предсказания":
    st.title("🎯 Получение одиночного предсказания")

    with st.form("single_prediction_form"):
        f1 = st.number_input("Признак 1 (feature_1)", value=15.0)
        f2 = st.selectbox("Признак 2 (feature_2)", options=[0, 1])
        f3 = st.slider(
            "Признак 3 (feature_3)", min_value=0, max_value=500, value=150
        )
        submitted = st.form_submit_button("Рассчитать")

    if submitted:
        input_data = np.array([[f1, f2, f3]])
        prediction = model.predict(input_data)[0]
        st.success(f"Результат работы модели: **{prediction}**")

# --- Страница 3 ---
elif page == "3. Загрузка файла":
    st.title("📁 Загрузка файла для пакетного предсказания")

    uploaded_file = st.file_uploader("Выберите CSV-файл с данными", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Предпросмотр загруженных данных:")
        st.dataframe(df.head(), use_container_width=True)

        st.session_state["uploaded_df"] = df
        st.success(
            "Файл загружен! Выберите **«4. Предсказание модели»** в меню слева."
        )

# --- Страница 4 ---
elif page == "4. Предсказание модели":
    st.title("📈 Предсказание модели")

    if "uploaded_df" not in st.session_state:
        st.warning("Сначала загрузите файл на странице **«3. Загрузка файла»**.")
    else:
        df = st.session_state["uploaded_df"].copy()
        df["prediction"] = model.predict(df)

        st.subheader("Таблица с результатами")
        st.dataframe(df, use_container_width=True)

        csv_result = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Скачать результаты (CSV)",
            data=csv_result,
            file_name="predictions.csv",
            mime="text/csv",
        )



