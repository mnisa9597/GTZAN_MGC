import streamlit as st
import requests

st.set_page_config(page_title="Музыкальный Классификатор", page_icon="🎵")

st.title("🎵 Определение жанра музыки")
st.write("Загрузите аудиофайл, чтобы узнать его жанр.")

API_URL = "http://127.0.0.1:9009/predict"

uploaded_file = st.file_uploader("Выберите аудиофайл...", type=["wav", "mp3"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')

    if st.button("Определить жанр", type="primary"):
        with st.spinner("Анализируем трек..."):
            try:
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post(API_URL, files=files)

                if response.status_code == 200:
                    result = response.json()

                    st.success(f"Результат: **{result['класс']}**")
                else:
                    st.error(f"Ошибка сервера (Код {response.status_code}): {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Не удалось подключиться к FastAPI. Убедитесь, что сервер uvicorn запущен на порту 8000.")
            except Exception as e:
                st.error(f"Произошла ошибка: {str(e)}")