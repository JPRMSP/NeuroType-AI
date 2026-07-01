import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier


# -----------------------------
# Train AI Model Automatically
# -----------------------------

@st.cache_resource
def train_model():

    np.random.seed(42)

    samples = 1000


    alpha = np.random.uniform(0,100,samples)
    beta = np.random.uniform(0,100,samples)
    theta = np.random.uniform(0,100,samples)
    delta = np.random.uniform(0,100,samples)


    labels = np.random.choice(
        [
        "A",
        "B",
        "C",
        "D",
        "SPACE"
        ],
        samples
    )


    data = pd.DataFrame({

        "alpha":alpha,
        "beta":beta,
        "theta":theta,
        "delta":delta,
        "label":labels

    })


    X=data.drop(
        "label",
        axis=1
    )

    y=data["label"]


    model = RandomForestClassifier(
        n_estimators=100
    )


    model.fit(
        X,
        y
    )


    return model



model=train_model()



# -----------------------------
# Streamlit UI
# -----------------------------


st.set_page_config(
    page_title="NeuroType AI",
    layout="wide"
)



st.title(
"🧠 NeuroType AI"
)


st.subheader(
"Brain Computer Interface Text Prediction"
)



st.write(
"""
A simulated EEG based HCI system.
Brain signals are converted into text using Machine Learning.
"""
)



# EEG visualization

st.header(
"Live EEG Signal"
)


eeg_signal=np.random.randn(100)


fig,ax=plt.subplots()

ax.plot(
    eeg_signal
)

ax.set_xlabel(
"Time"
)

ax.set_ylabel(
"EEG Amplitude"
)


st.pyplot(fig)



# Inputs

st.header(
"EEG Brain Features"
)


alpha=st.slider(
"Alpha Wave",
0.0,
100.0,
50.0
)


beta=st.slider(
"Beta Wave",
0.0,
100.0,
50.0
)


theta=st.slider(
"Theta Wave",
0.0,
100.0,
50.0
)


delta=st.slider(
"Delta Wave",
0.0,
100.0,
50.0
)



# Prediction


if st.button(
"Decode Brain Signal"
):


    input_signal=np.array(
        [[
        alpha,
        beta,
        theta,
        delta
        ]]
    )


    result=model.predict(
        input_signal
    )


    probability=max(
        model.predict_proba(
            input_signal
        )[0]
    )



    st.success(
    f"Predicted Character : {result[0]}"
    )


    st.info(
    f"Confidence : {probability*100:.2f}%"
    )



    if "text" not in st.session_state:

        st.session_state.text=""


    if result[0]=="SPACE":

        st.session_state.text+=" "

    else:

        st.session_state.text+=result[0]


    st.subheader(
    "Generated Text"
    )


    st.code(
    st.session_state.text
    )



st.divider()


st.caption(
"""
FI1912 Brain Control Interfaces Project

Concepts:
HCI | Usability | EEG Signal Processing |
Machine Learning | Brain Computer Interface
"""
)
