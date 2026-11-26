import streamlit as st

st.set_page_config(page_title="Coffee or Coffin", layout="centered")
st.title("Coffee or Coffin")
st.subheader("Coffee and health exploration")

st.write(
    "This project will explore whether coffee intake is associated with health "
    "patterns in the available dataset."
)
st.info(
    "This is a placeholder. The current synthetic dataset has no mortality "
    "outcome, so the app cannot predict early death or provide medical advice."
)

st.markdown("### Planned workflow")
st.markdown(
    "- Load and prepare the dataset.\n"
    "- Explore patterns in coffee intake and health measures.\n"
    "- Add and evaluate a model when a suitable outcome is available."
)
