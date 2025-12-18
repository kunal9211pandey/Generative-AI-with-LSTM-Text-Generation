import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import re

# Page configuration
st.set_page_config(
    page_title="Shakespeare Text Generator",
    page_icon="🎭",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stTextArea textarea {
        background-color: #1e1e1e;
        color: #ffffff;
        font-family: 'Courier New', monospace;
        font-size: 16px;
    }
    .generated-text {
        background-color: #1e1e1e;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        color: #ffffff;
        font-family: 'Georgia', serif;
        font-size: 18px;
        line-height: 1.6;
        white-space: pre-wrap;
        margin: 20px 0;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 10px 30px;
        border-radius: 5px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("🎭 Shakespeare Text Generator")
st.markdown("### Generate Shakespeare-style text using LSTM")
st.markdown("---")

# Load model and mappings
@st.cache_resource
def load_model_and_mappings():
    try:
        # Load the trained model
        model = keras.models.load_model('best_model.keras')
        
        # Load character mappings
        with open('char_to_idx.pkl', 'rb') as f:
            char_to_idx = pickle.load(f)
        
        with open('idx_to_char.pkl', 'rb') as f:
            idx_to_char = pickle.load(f)
        
        return model, char_to_idx, idx_to_char
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please make sure 'best_model.keras', 'char_to_idx.pkl', and 'idx_to_char.pkl' are in the same directory.")
        return None, None, None

# Text generation function
def generate_text(model, char_to_idx, idx_to_char, seed_text, num_chars=500, temperature=1.0, seq_length=100):
    """Generate text using the trained model"""
    
    # Prepare seed text
    seed_text = seed_text.lower()
    
    # Clean seed text - remove characters not in vocabulary
    cleaned_seed = ''.join([c for c in seed_text if c in char_to_idx])
    
    # If cleaned seed is empty or too short, return error
    if len(cleaned_seed) == 0:
        return "Error: Seed text contains no valid characters!"
    
    # If seed is shorter than seq_length, pad it
    if len(cleaned_seed) < seq_length:
        # Pad with spaces
        cleaned_seed = ' ' * (seq_length - len(cleaned_seed)) + cleaned_seed
    
    generated_text = cleaned_seed[-seq_length:]
    
    # Generate characters one by one
    for i in range(num_chars):
        # Take last seq_length characters
        input_seq = generated_text[-seq_length:]
        
        # Convert to indices
        input_indices = [char_to_idx[c] for c in input_seq]
        input_array = np.array([input_indices]).reshape(1, seq_length)
        
        # Predict next character
        predictions = model.predict(input_array, verbose=0)[0]
        
        # Apply temperature sampling
        if temperature == 0:
            next_idx = np.argmax(predictions)
        else:
            predictions = np.asarray(predictions).astype('float64')
            predictions = np.log(predictions + 1e-10) / temperature
            exp_preds = np.exp(predictions)
            predictions = exp_preds / np.sum(exp_preds)
            next_idx = np.random.choice(len(predictions), p=predictions)
        
        next_char = idx_to_char[next_idx]
        generated_text += next_char
    
    return generated_text

# Load model
model, char_to_idx, idx_to_char = load_model_and_mappings()

if model is not None:
    # Sidebar
    st.sidebar.header("Settings")
    
    # Predefined seed texts
    st.sidebar.subheader("Quick Seeds")
    predefined_seeds = {
        "To be or not to be": "to be or not to be",
        "All the world's a stage": "all the world's a stage",
        "Shall I compare thee": "shall i compare thee",
        "Love": "love",
        "Death": "death",
        "King": "king",
        "Fair": "fair"
    }
    
    selected_seed = st.sidebar.selectbox(
        "Choose a seed:",
        options=list(predefined_seeds.keys())
    )
    
    st.sidebar.markdown("---")
    
    # Parameters
    st.sidebar.subheader("Generation Parameters")
    
    num_chars = st.sidebar.slider(
        "Number of characters to generate:",
        min_value=100,
        max_value=1000,
        value=400,
        step=50
    )
    
    temperature = st.sidebar.slider(
        "Temperature (creativity):",
        min_value=0.2,
        max_value=2.0,
        value=0.8,
        step=0.1,
        help="Lower = more conservative, Higher = more creative"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Temperature Guide:**
    - 0.2-0.5: Conservative, predictable
    - 0.5-1.0: Balanced
    - 1.0-2.0: Creative, experimental
    """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Seed Text")
        
        # Custom seed text input
        use_custom = st.checkbox("Use custom seed text")
        
        if use_custom:
            seed_text = st.text_input(
                "Enter your seed text:",
                value="to be or not to be",
                help="Enter the starting text for generation"
            )
        else:
            seed_text = predefined_seeds[selected_seed]
            st.info(f"Using seed: **{seed_text}**")
    
    with col2:
        st.subheader("Model Info")
        st.write(f"**Vocabulary Size:** {len(char_to_idx)} characters")
        st.write(f"**Sequence Length:** 100 characters")
        st.write(f"**Model Accuracy:** ~56.53%")
    
    st.markdown("---")
    
    # Generate button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        generate_button = st.button("Generate Shakespeare Text", use_container_width=True)
    
    # Generate text
    if generate_button:
        if seed_text.strip() == "":
            st.error("Please enter a seed text!")
        else:
            with st.spinner("Generating Shakespeare-style text..."):
                try:
                    generated = generate_text(
                        model, 
                        char_to_idx, 
                        idx_to_char, 
                        seed_text, 
                        num_chars, 
                        temperature
                    )
                    
                    st.success("Text generated successfully!")
                    
                    # Display generated text
                    st.markdown("### Generated Text:")
                    st.markdown(f'<div class="generated-text">{generated}</div>', unsafe_allow_html=True)
                    
                    # Download button
                    st.download_button(
                        label="Download Generated Text",
                        data=generated,
                        file_name="shakespeare_generated.txt",
                        mime="text/plain"
                    )
                    
                except Exception as e:
                    st.error(f"Error generating text: {e}")
    
    # Examples section
    st.markdown("---")
    with st.expander("See Example Outputs"):
        st.markdown("""
        **Example with seed "to be or not to be" (Temperature 0.8):**
        
        > first citizen: before we proceed any further, hear me speak. all: speak, speak. 
        > first citizen: you are the consul of them. cominius: the gods give you were so 
        > dissentious true, the gods seem to the people, the consul of the common more...
        
        **Example with seed "love" (Temperature 0.8):**
        
        > first citizen: you are too frank from them; and then comes with makes a volsce, 
        > never made him, if i can proceed you all. first senator: lay say, down to them...
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
    <p>Built with Streamlit | LSTM Text Generation Model</p>
    <p>Dataset: Complete Works of Shakespeare</p>
    </div>
    """, unsafe_allow_html=True)

else:
    st.error("Failed to load model. Please check if all required files are present.")
    st.info("""
    Required files:
    - `best_model.keras` (trained model)
    - `char_to_idx.pkl` (character to index mapping)
    - `idx_to_char.pkl` (index to character mapping)
    
    Make sure these files are in the same directory as this script.
    """)