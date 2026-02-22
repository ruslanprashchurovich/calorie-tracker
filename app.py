import streamlit as st
import os
import base64
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from a .env file if present
load_dotenv()

# Set up the page layout
st.set_page_config(page_title="AI Calorie Tracker", page_icon="🥗", layout="centered")


def encode_image(uploaded_file):
    """Encodes the uploaded Streamlit file to a base64 string."""
    return base64.b64encode(uploaded_file.getvalue()).decode("utf-8")


def get_nutritional_info(base64_image, mime_type):
    """Sends the image to the Hugging Face model and retrieves nutritional info."""
    # Ensure the token exists
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        st.error(
            "HF_TOKEN environment variable is not set. Please set it to use the app."
        )
        return None

    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=hf_token,
    )

    # Specific prompt to guide the model's output
    prompt_text = (
        "Analyze this image of food. Estimate the nutritional value including "
        "Total Calories, Fats (g), Proteins (g), and Carbohydrates (g). "
        "Provide a brief breakdown of the food items you recognize, followed by "
        "a clear list or table of the estimated macros."
    )

    try:
        completion = client.chat.completions.create(
            model="moonshotai/Kimi-K2.5:novita",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                # Format the base64 string as a Data URI
                                "url": f"data:{mime_type};base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            # Optional: Add parameters to control output length/creativity if needed
            max_tokens=500,
        )
        return completion.choices[0].message.content

    except Exception as e:
        st.error(f"An error occurred while contacting the model: {e}")
        return None


# --- UI Components ---

st.title("🥗 AI Calorie & Macro Tracker")
st.write(
    "Upload an image of your meal, and our AI model will estimate the calories, fats, proteins, and carbohydrates."
)

uploaded_file = st.file_uploader(
    "Choose an image...", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption="Uploaded Meal", use_container_width=True)

    if st.button("Analyze Food 🔍", type="primary"):
        with st.spinner("Analyzing your meal..."):
            # Determine mime type for the Data URI
            mime_type = "image/jpeg"
            if uploaded_file.name.lower().endswith("png"):
                mime_type = "image/png"
            elif uploaded_file.name.lower().endswith("webp"):
                mime_type = "image/webp"

            # Convert to base64
            base64_image = encode_image(uploaded_file)

            # Fetch result
            result = get_nutritional_info(base64_image, mime_type)

            if result:
                st.success("Analysis Complete!")
                st.markdown("### Estimated Nutritional Info")
                st.info(result)
                st.caption(
                    "⚠️ **Disclaimer:** These are AI-generated estimates based on visual appearance. Actual nutritional values may vary based on hidden ingredients, cooking methods, and portion sizes."
                )
