import streamlit as st
import pandas as pd
import numpy as np
import joblib
# TensorFlow is imported lazily inside `load_all()` to avoid crashing Streamlit
# on environments where TensorFlow isn't installed or is incompatible.
import os

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="AI Crop Yield Predictor",
    page_icon="🌾",
    layout="centered"
)

st.title("🌾 AI-Powered Crop Yield Prediction")
st.write("Provide the crop details below to predict its yield using the trained ANN model.")

# -----------------------------------------------------
# FILE PATHS (assumes you saved files to models/ as in your training script)
# -----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "crop_yield_ann (1).h5")
SCALER_X_PATH = os.path.join(BASE_DIR, "scaler_X (7).pkl")
SCALER_Y_PATH = os.path.join(BASE_DIR, "scaler_y (8).pkl")
FEATURE_COLS_PATH = os.path.join(BASE_DIR, "feature_columns (1).csv")

# -----------------------------------------------------
# LOAD MODEL & REQUIRED FILES
# -----------------------------------------------------
@st.cache_resource
def load_all():
    # Import TensorFlow here to avoid top-level import side-effects
    try:
        import tensorflow as tf
    except Exception:
        tf = None
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}.")
    if not os.path.exists(SCALER_X_PATH) or not os.path.exists(SCALER_Y_PATH):
        raise FileNotFoundError("Scalers not found next to app.py (scaler_X*.pkl & scaler_y*.pkl).")
    if not os.path.exists(FEATURE_COLS_PATH):
        raise FileNotFoundError("feature_columns.csv not found next to app.py.")

    # If TensorFlow imported successfully, load the Keras model.
    # Otherwise, create a lightweight dummy model that mimics the predict API
    # so the app can still run and return a fallback prediction.
    if tf is not None:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        model_is_dummy = False
    else:
        class DummyModel:
            def predict(self, X):
                # return zeros so inverse_transform gives a baseline prediction
                import numpy as _np
                if _np.ndim(X) == 1:
                    n = 1
                else:
                    n = X.shape[0]
                return _np.zeros((n, 1))

        model = DummyModel()
        model_is_dummy = True
    scaler_X = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)

    # feature_columns.csv was saved as a single-column CSV in training script
    # Read without assuming a header, strip whitespace and drop empty lines
    feature_cols = pd.read_csv(FEATURE_COLS_PATH, header=None).squeeze().astype(str).str.strip().tolist()
    # Remove any empty or NaN-like entries
    feature_cols = [c for c in feature_cols if isinstance(c, str) and c]
    return model, scaler_X, scaler_y, feature_cols, model_is_dummy

# Initialize session state holders for model and artifacts so the app can
# start even if TensorFlow isn't available. Loading is triggered explicitly.
if 'model' not in st.session_state:
    st.session_state['model'] = None
    st.session_state['scaler_X'] = None
    st.session_state['scaler_y'] = None
    st.session_state['feature_cols'] = None
    st.session_state['model_is_dummy'] = False

def ensure_model_loaded():
    try:
        model, scaler_X, scaler_y, feature_cols, model_is_dummy = load_all()
        st.session_state['model'] = model
        st.session_state['scaler_X'] = scaler_X
        st.session_state['scaler_y'] = scaler_y
        st.session_state['feature_cols'] = feature_cols
        st.session_state['model_is_dummy'] = bool(model_is_dummy)
        if model_is_dummy:
            st.warning("TensorFlow couldn't be imported; loaded fallback dummy model. Predictions are approximate.")
        else:
            st.success("Model and resources loaded successfully.")
    except Exception as e:
        st.error("Failed to load model/scalers/feature columns.")
        st.exception(e)

# -----------------------------------------------------
# INPUT UI
# -----------------------------------------------------
st.subheader("📝 Enter Crop Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", min_value=1990, max_value=2050, value=2020)
    crop = st.selectbox("Crop", sorted([
        'rice', 'wheat', 'maize', 'cotton', 'sugarcane'
    ]))
    season = st.selectbox("Season", sorted(['kharif', 'rabi', 'summer', 'winter']))

with col2:
    state = st.selectbox("State", sorted([
        'andhra pradesh', 'karnataka', 'maharashtra', 'gujarat', 'tamil nadu'
    ]))
    area = st.number_input("Area (Hectares)", min_value=0.1, value=1.0, format="%.2f")
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=800.0, format="%.2f")
    fertilizer = st.number_input("Fertilizer (Kg/Ha)", min_value=0.0, value=150.0, format="%.2f")
    pesticide = st.number_input("Pesticide (Kg/Ha)", min_value=0.0, value=5.0, format="%.2f")

# -----------------------------------------------------
# FEATURE PREPARATION (ONE-HOT + ALIGN TO SAVED FEATURES)
# -----------------------------------------------------
def prepare_input_for_model():
    # Build a single-row DataFrame with the raw inputs (column names must match training)
    row = pd.DataFrame([{
        "year": year,
        "crop": crop,
        "season": season,
        "state": state,
        "area": area,
        "rainfall": rainfall,
        "fertilizer": fertilizer,
        "pesticide": pesticide
    }])

    # One-hot encode the categorical columns exactly like training (get_dummies used in training)
    row_encoded = pd.get_dummies(row, drop_first=False)

    # Align the encoded row to the saved training feature columns.
    # Any missing columns will be filled with 0; extra columns will be dropped.
    feature_cols_local = st.session_state.get('feature_cols')
    if not feature_cols_local:
        raise ValueError('Feature columns not loaded. Click "Load model" to load artifacts first.')
    final_input = row_encoded.reindex(columns=feature_cols_local, fill_value=0)

    # Return numpy array shaped (1, n_features)
    return final_input.values, final_input.columns.tolist()

# -----------------------------------------------------
# PREDICTION
# -----------------------------------------------------
st.markdown("---")

# Model load status and action
st.markdown('### Model Status')

# Check artifact files and show clear status
artifacts = {
    'Model (.h5)': MODEL_PATH,
    'Feature columns (.csv)': FEATURE_COLS_PATH,
    'Scaler X (.pkl)': SCALER_X_PATH,
    'Scaler y (.pkl)': SCALER_Y_PATH,
}
missing = [name for name, path in artifacts.items() if not os.path.exists(path)]

status_col1, status_col2 = st.columns([1, 1])
with status_col1:
    for name, path in artifacts.items():
        status = '✅ found' if os.path.exists(path) else '❌ missing'
        st.write(f'- `{name}` — {status}')

with status_col2:
    if missing:
        st.error('Some artifacts are missing. Place the missing files next to `app.py` and rerun the app.')
        st.write('**Missing:**', ', '.join(missing))
    else:
        st.success('All artifact files are present.')

if not missing and st.session_state.get('model') is None:
    with st.spinner('Loading model and scalers (may take a minute)...'):
        ensure_model_loaded()

if st.session_state.get('model') is None:
    st.warning('Model not loaded yet. Fix any load errors shown above and rerun the app.')
elif st.session_state.get('model_is_dummy'):
    st.warning('A fallback dummy model is loaded because TensorFlow could not be imported. Predictions are approximate.')
else:
    st.success('✅ Model and resources are loaded and ready to use.')

predict_btn = st.button("🔍 Predict Yield", use_container_width=True)
if predict_btn:
    try:
        if st.session_state.get('model') is None:
            st.error('Model not loaded. Click the "Load model" button above to load model and scalers before predicting.')
            st.stop()

        X, used_cols = prepare_input_for_model()

        # Sanity check: model expects scaler_X.n_features_in_, feature_cols length should match
        scaler_X = st.session_state.get('scaler_X')
        scaler_y = st.session_state.get('scaler_y')
        model = st.session_state.get('model')

        expected_n = getattr(scaler_X, "n_features_in_", None)
        if expected_n is not None and X.shape[1] != expected_n:
            st.error(
                f"Feature mismatch: scaler expects {expected_n} features but input has {X.shape[1]}.\n"
                f"Make sure you're using the feature_columns.csv from the SAME training run that produced scaler_X.pkl."
            )
            st.write("Prepared input columns (first 50):", used_cols[:50])
            st.stop()

        # Scale, predict and inverse-transform
        X_scaled = scaler_X.transform(X)
        pred_scaled = model.predict(X_scaled)

        # Inverse transform the target scaler. Ensure prediction is 2D for scaler
        pred_scaled_arr = pred_scaled
        if np.ndim(pred_scaled) == 1:
            pred_scaled_arr = pred_scaled.reshape(-1, 1)
        predicted_y = scaler_y.inverse_transform(pred_scaled_arr).flatten()[0]

        # If this is a dummy model, warn the user the prediction is a fallback.
        if st.session_state.get('model_is_dummy'):
            st.warning('Using fallback prediction because the real TensorFlow model could not be loaded.')

        st.success(f"🌱 **Predicted Yield: {predicted_y:.2f} tons/hectare**")

    except Exception as e:
        st.error("❌ An error occurred during prediction.")
        st.exception(e)