"""Minimal Streamlit UI for the Gita reflection chatbot."""
import streamlit as st
from dotenv import load_dotenv

from rag import answer_concern

load_dotenv()
st.set_page_config(page_title="Gita Reflection", page_icon="🪷")
st.title("🪷 Gita Reflection")
st.caption("Share what's on your mind. I'll look for a related passage and offer a brief reflection.")
st.info("This is a reflective reading aid, not professional mental health support. If you may be in immediate danger, contact local emergency services or someone you trust now.")

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if concern := st.chat_input("What has been troubling you?"):
    st.session_state.messages.append({"role": "user", "content": concern})
    with st.chat_message("user"):
        st.markdown(concern)
    with st.chat_message("assistant"):
        with st.spinner("Finding a relevant passage…"):
            try:
                response, sources = answer_concern(concern)
                st.markdown(response)
                if sources:
                    with st.expander("Passages considered"):
                        for source in sources:
                            st.markdown(f"**{source['chapter']}:{source['verse']} · {source['translation']}**")
                            st.write(source["text"])
            except Exception as exc:
                response = f"I couldn't respond just now: {exc}"
                st.error(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
