import streamlit as st

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="centered")

pages = [
    st.Page("ask_page.py", title="Ask", icon="💬", url_path="ask", default=True),
    st.Page("upload_page.py", title="Upload", icon="📄", url_path="upload"),
]

st.navigation(pages).run()