import streamlit as st
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.generate_story import generate

st.set_page_config(page_title="AI Story Generator", layout="centered")

st.title("✨ AI Story Generator")
st.write("Generate creative stories using LSTM (Generative AI)")

# Input
text = st.text_input("Enter starting words")

# Controls
length = st.slider("Story Length", 20, 150, 80)
temp = st.slider("Creativity (Temperature)", 0.3, 1.2, 0.8)

# 🔥 UPDATED PART
if st.button("Generate Story"):
    st.session_state["story"] = generate(text, num_words=length, temperature=temp)

if "story" in st.session_state:
    st.write(st.session_state["story"])