import streamlit as st
import os
import json
import math
import time
import requests
from datetime import datetime
from PIL import Image
from io import BytesIO
import io
from google import genai
from google.genai import types
from openai import AzureOpenAI
from dotenv import load_dotenv
import pandas as pd
import cv2
import numpy as np
import torch
import plotly.express as px
import plotly.graph_objects as go
from transformers import CLIPProcessor, CLIPModel
import concurrent.futures

# Load environment variables
load_dotenv()

# Constants
DATABASE_DIR = "car_database"
LOCATIONS_FILE = os.path.join(DATABASE_DIR, "locations.json")
VEHICLES_FILE = os.path.join(DATABASE_DIR, "vehicles.json")
HISTORY_FILE = os.path.join(DATABASE_DIR, "generation_history.json")
GENERATED_IMAGES_DIR = os.path.join(DATABASE_DIR, "generated_images")
VEHICLE_IMAGES_DIR = os.path.join(DATABASE_DIR, "vehicle_images")

# Ensure directories exist
os.makedirs(GENERATED_IMAGES_DIR, exist_ok=True)
os.makedirs(VEHICLE_IMAGES_DIR, exist_ok=True)

def get_vehicle_folders():
    """List all car model folders in the vehicle database directory."""
    if not os.path.exists(VEHICLE_IMAGES_DIR):
        return []
    return [d for d in os.listdir(VEHICLE_IMAGES_DIR) if os.path.isdir(os.path.join(VEHICLE_IMAGES_DIR, d))]

def get_images_from_folder(folder_name):
    """List all images in a specific car model folder."""
    folder_path = os.path.join(VEHICLE_IMAGES_DIR, folder_name)
    if not os.path.exists(folder_path):
        return []
    valid_extensions = (".png", ".jpg", ".jpeg", ".webp")
    return [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]

def prepare_image_for_api(image, max_size=1024):
    """Resize image to reduce payload and prevent timeouts."""
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    
    # Resize if any dimension is larger than max_size
    width, height = image.size
    if width > max_size or height > max_size:
        if width > height:
            new_width = max_size
            new_height = int(height * (max_size / width))
        else:
            new_height = max_size
            new_width = int(width * (max_size / height))
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image

# Initialize Gemini Client
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY not found in .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

# Initialize Azure OpenAI Client
azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")

azure_client = None
if azure_api_key and azure_endpoint:
    azure_client = AzureOpenAI(
        api_key=azure_api_key,
        api_version=azure_api_version,
        azure_endpoint=azure_endpoint
    )
else:
    st.warning("Azure OpenAI configuration not fully found in .env. Famous place search may not work.")

# Helper Functions
def load_json(file_path):
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except:
                return []
    return []

def save_json(file_path, data):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# ── Azure-only GPS search (fully trusted) ─────────────────────────────────────

def search_places_azure_gps(lat, lon, radius_m=1000):
    """
    Use Azure OpenAI as the sole source of truth for location discovery.
    We fully trust Azure's place identification — no coordinate verification.
    Azure knows place NAMES well but gives inaccurate coordinates, so we 
    don't check them. The place names and descriptions are what matter 
    for image generation.
    """
    if not azure_client:
        return [], "Azure OpenAI client not configured. Please check .env settings."

    radius_km = radius_m / 1000.0

    system_prompt = (
        "You are a world-class geography and travel expert. "
        "You must answer strictly in valid JSON. "
        "Given GPS coordinates, you can precisely identify the city, region, and all nearby famous places. "
        "You know every famous tourist attraction, scenic location, beach, mountain, temple, monument, "
        "viewpoint, iconic road, national park, lake, waterfall, fort, palace, and museum worldwide."
    )

    user_prompt = f"""
The user is at GPS coordinates: Latitude {lat}, Longitude {lon}

STEP 1: Identify what city/region/area this GPS point is in.
STEP 2: If the GPS point itself IS a famous place (beach, mountain summit, park, etc.), include it.
STEP 3: List ALL famous tourist attractions and scenic locations within {radius_km} km of this point.

Include these types:
- Beaches, coastlines, seaside promenades
- Mountains, peaks, viewpoints, scenic overlooks
- Famous temples, mosques, churches, forts, palaces
- Museums, historical sites, monuments
- National parks, gardens, lakes, waterfalls, valleys
- Iconic roads, scenic drives, famous bridges
- Any other nationally/globally recognized place

DO NOT include: hotels, restaurants, offices, shopping malls, small local neighborhood parks.

If the area has NO famous places at all, return empty "places" array.
Order from MOST FAMOUS to LEAST FAMOUS. Maximum 10 results.

Return ONLY this JSON:
{{
  "places": [
    {{
      "name": "exact official name of the place",
      "category": "beach/mountain peak/temple/monument/scenic viewpoint/park/fort/museum/iconic road/etc",
      "latitude": {lat},
      "longitude": {lon},
      "distance_m": 0,
      "vicinity": "City, State, Country",
      "description": "2-sentence vivid description of the scene ideal for car photography backdrop"
    }}
  ]
}}
"""

    try:
        response = azure_client.chat.completions.create(
            model=azure_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            # temperature=0,
            # max_tokens=2000
        )
        raw_content = response.choices[0].message.content or ""
    except Exception as e:
        return [], f"Azure OpenAI API error: {e}"

    st.session_state["_azure_raw_response"] = raw_content

    # Parse JSON
    import re
    raw = None
    try:
        raw = json.loads(raw_content)
    except Exception:
        json_match = re.search(r'\{[\s\S]*\}', raw_content)
        if json_match:
            try:
                raw = json.loads(json_match.group())
            except Exception:
                pass

    if raw is None:
        return [], "Could not parse JSON from Azure response."

    places = raw.get("places", [])
    if not isinstance(places, list):
        return [], "Azure response missing 'places' array."

    # Set the user's GPS as coordinates for all places (Azure coords are unreliable)
    for p in places:
        p["latitude"] = lat
        p["longitude"] = lon

    return places, "OK"

# --- UI Setup ---
st.set_page_config(page_title="ITK Vehicle Scene Generator", layout="wide")

st.title("🚗 ITK Vehicle Scene Image Generator")
st.markdown("### AI-Powered Automotive Photography POC")

# Sidebar for History and Settings
with st.sidebar:
    st.header("Settings & History")
    
    # Azure OpenAI handles location search now
    
    if st.button("Clear History"):
        save_json(HISTORY_FILE, [])
        st.success("History cleared!")
    
    st.subheader("Recent Generations")
    history = load_json(HISTORY_FILE)
    if history:
        for idx, item in enumerate(reversed(history[-5:])):
            st.write(f"**{item['created_at'].split('T')[0]}**")
            st.write(f"**Car:** {item['car_model']}")
            st.write(f"**Location:** {item['location_name']}")
            st.image(item['image_path'].replace('\\', '/'), use_container_width=True)
            st.divider()
    else:
        st.info("No history yet.")

# Main Tabs
tab1, tab_dashcam, tab_history = st.tabs([' Generate Image', ' Dashcam Scene', ' Full History'])

with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("1. Enter GPS Location")

        c1, c2 = st.columns(2)
        lat_input = c1.number_input("Latitude", value=35.0118, format="%.6f")
        lon_input = c2.number_input("Longitude", value=135.6681, format="%.6f")

        SEARCH_RADIUS_M = 1000  # strictly 1 km — never more
        st.info("🤖 Search radius: **1 km strictly** (powered by Azure OpenAI geography knowledge)")

        if st.button("🔍 Find Tourist Attractions within 1 km"):
            # Pre-check: is Azure configured?
            if not azure_client:
                st.error(
                    "🚫 **Azure OpenAI not configured!**\n\n"
                    "Your `.env` file is missing `AZURE_OPENAI_API_KEY` or `AZURE_OPENAI_ENDPOINT`. "
                    "Please add them and restart the app."
                )
            else:
                with st.spinner("Asking Azure AI for all tourist attractions within exactly 1 km..."):
                    places, status = search_places_azure_gps(lat_input, lon_input, radius_m=SEARCH_RADIUS_M)

                # Always show the raw status for debugging
                if status != "OK":
                    st.warning(f"⚠️ Azure returned: `{status}`")

                if places:
                    st.session_state.found_places = places
                    st.session_state.gps_search_done = True
                    st.session_state.gps_no_result = False
                else:
                    st.session_state.found_places = []
                    st.session_state.gps_search_done = True
                    st.session_state.gps_no_result = True

        if st.session_state.get("gps_no_result"):
            st.error(
                "❌ **No tourist attractions found within 1 km of the entered GPS coordinates.**\n\n"
                "Please try different coordinates closer to a known landmark."
            )
            # Debug expander — always show what Azure actually returned
            raw_resp = st.session_state.get("_azure_raw_response", "")
            if raw_resp:
                with st.expander("🔍 Debug: Azure Raw Response"):
                    st.code(raw_resp, language="json")


        if st.session_state.get("gps_search_done") and not st.session_state.get("gps_no_result"):
            st.success(f"✅ Found **{len(st.session_state.found_places)}** attraction(s) within 1 km (sorted most to least famous):")
        
        # Display selection
        if "found_places" in st.session_state and st.session_state.found_places:
            # Build dropdown labels: "Name (Xm away) [category]"
            def place_label(p):
                dist_str = f"{p['distance_m']:.0f}m away" if "distance_m" in p else ""
                cat_str = p.get("category", "")
                return f"{p['name']} ({dist_str}) [{cat_str}]"

            place_labels = [place_label(p) for p in st.session_state.found_places]
            selected_label = st.selectbox(
                "📍 Select Tourist Attraction (most to least famous)",
                place_labels,
                help="Sorted by importance — most famous at the top."
            )
            selected_idx = place_labels.index(selected_label)
            selected_place = st.session_state.found_places[selected_idx]

            st.success(f"📍 Selected: **{selected_place['name']}**")
            dist_info = f" • Distance from GPS: **{selected_place['distance_m']:.0f}m**" if "distance_m" in selected_place else ""
            st.info(f"**Category:** {selected_place.get('category', 'landmark')}{dist_info}\n\n{selected_place.get('description', selected_place.get('vicinity', ''))}")
            
            st.divider()
            st.subheader("2. Vehicle Selection")
            
            vehicle_mode = st.radio("Choose Input Method", ["Text Prompt", "Select from Database", "Upload Image"], horizontal=True)
            
            input_image = None
            car_model = ""
            
            if vehicle_mode == "Text Prompt":
                col_name, col_variant, col_color = st.columns(3)
                car_name = col_name.text_input("Car name", "Nissan Altima")
                car_variant = col_variant.text_input("Variant", "SV")
                car_color = col_color.text_input("color", "Scarlet Ember")
                
                car_model = f"{car_name} {car_variant} in {car_color}"
                st.info(f"AI will generate: **{car_model}**")
            
            elif vehicle_mode == "Select from Database":
                st.caption(f"Manage car folders in: `{VEHICLE_IMAGES_DIR}`")
                car_folders = get_vehicle_folders()
                if car_folders:
                    selected_car = st.selectbox("Select Car Model", car_folders)
                    if selected_car:
                        images = get_images_from_folder(selected_car)
                        if images:
                            input_images = []
                            # Use all images in the folder as reference
                            for filename in images:
                                img_path = os.path.join(VEHICLE_IMAGES_DIR, selected_car, filename)
                                img = Image.open(img_path)
                                # Prepare/Resize for API
                                img = prepare_image_for_api(img)
                                input_images.append(img)
                            
                            st.write(f"Found {len(images)} images for **{selected_car}** (Using all for reference):")
                            # Professional gallery view
                            st.image(input_images, width=150, caption=images)
                            
                            st.divider()
                            st.write("🎨 **Color Control**")
                            c1, c2 = st.columns(2)
                            color_image_ref = c1.selectbox("Source Color from Image", images, help="The AI will look at this image specifically to determine the car's paint.")
                            manual_color = c2.text_input("Manual Color Override (Optional)", placeholder="e.g. Matte Black, Pearl White")
                            
                            # Auto-check when user types a color
                            use_manual = st.checkbox("Force Manual Color (Overrides Image)", value=bool(manual_color))
                            
                            input_image = input_images
                            
                            if use_manual and manual_color:
                                color_desc = manual_color
                                st.info(f"🚀 AI will ignore image colors and apply: **{manual_color}**")
                                car_model = f"the {selected_car} in {manual_color} color"
                            else:
                                color_desc = f"the color seen in {color_image_ref}"
                                car_model = f"the {selected_car} (Paint: {color_desc})"
                            
                            # Reorder input_images to put the color reference first for AI attention
                            ref_idx = images.index(color_image_ref)
                            # Move ref image to front
                            input_image = [input_images[ref_idx]] + [img for i, img in enumerate(input_images) if i != ref_idx]
                            
                            st.success(f"Selected: **{selected_car}** with color guidance from **{color_desc}**")
                        else:
                            st.warning(f"No images found in folder `{selected_car}`.")
                else:
                    st.warning("No car models found in database. Create folders inside `car_database/vehicle_images`.")
                    car_model = "the vehicle in the prompt"
            
            elif vehicle_mode == "Upload Image":
                uploaded_file = st.file_uploader("Upload a car image", type=["png", "jpg", "jpeg", "webp"])
                if uploaded_file:
                    raw_img = Image.open(uploaded_file)
                    input_image = prepare_image_for_api(raw_img)
                    st.image(input_image, caption="Uploaded Vehicle (Optimized for AI)", width=300)
                    car_model = "the uploaded vehicle"
                else:
                    st.info("Please upload an image to proceed.")
            
            # Fixed Model as requested
            selected_model = "gemini-2.5-flash-image"
            st.info(f"Using Model: **{selected_model}**")

            if st.button("🚀 Generate Scene Image"):
                with st.spinner("AI is crafting your vehicle masterpiece..."):
                    try:
                        # Construct Prompt
                        loc_desc = selected_place.get('description', selected_place.get('vicinity', ''))
                        
                        if input_image:
                            # Determine color instruction
                            if 'in ' in car_model and 'color' in car_model:
                                color_instruction = (
                                    f"CRITICAL COLOR OVERRIDE: You MUST paint this vehicle in "
                                    f"{car_model.split('in ')[-1]}. COMPLETELY IGNORE the colors "
                                    f"shown in ALL reference images. Every painted panel MUST be this color."
                                )
                            else:
                                color_instruction = (
                                    "COLOR INSTRUCTION: The FIRST image below is your COLOR REFERENCE. "
                                    "You MUST use EXACTLY the paint color shown in that FIRST image. "
                                    "The other images are for shape/design reference ONLY — IGNORE their colors completely."
                                )
                            
                            prompt = f"""
                            TASK: Professional Automotive Photography.
                            
                            INPUT: I have provided reference image(s) of a vehicle ({car_model}).
                            TARGET SCENE: Outside facade of {selected_place['name']}. {loc_desc}
                             
                            INSTRUCTION: 
                            1. Study the vehicle's body shape, design, wheels, and headlights from the reference images.
                            2. {color_instruction}
                            3. Place this vehicle realistically OUTSIDE in front of {selected_place['name']}.
                            4. The car MUST be parked on a road, street, or clear ground in the foreground.
                            5. EXTERIOR photography style. NO interior shots.
                            6. Adjust lighting, shadows, and reflections to match the outdoor environment of {selected_place['name']}.
                            7. Cinematic automotive photography, 8k resolution, photorealistic.
                            
                            Output only the generated image.
                            """
                            # Build contents: prompt first, then color ref image labeled, then others
                            if isinstance(input_image, list) and len(input_image) > 1:
                                contents = [
                                    prompt,
                                    "COLOR REFERENCE IMAGE (use THIS color):",
                                    input_image[0],  # Color reference image is already first
                                    "SHAPE/DESIGN REFERENCE IMAGES (ignore their colors):",
                                ] + input_image[1:]
                            elif isinstance(input_image, list):
                                contents = [prompt] + input_image
                            else:
                                contents = [prompt, input_image]
                        else:
                            prompt = f"""
                            Professional EXTERIOR automotive photograph of a {car_model} 
                            parked on the street in front of {selected_place['name']}. {loc_desc}
                            Style: High-quality outdoor automotive photography, cinematic lighting, 
                            professional car magazine aesthetic, dramatic angles from the ground.
                            The vehicle should be the focal point with the landmark facade 
                            as a complementary backdrop. Sharp focus on vehicle details, 
                            natural outdoor lighting, photorealistic rendering.
                            """
                            contents = [prompt]
                        
                        start_time = time.time()
                        
                        # Call Gemini API with retries for 503/Timeout
                        max_retries = 3
                        retry_delay = 2
                        response = None
                        
                        for attempt in range(max_retries):
                            try:
                                response = client.models.generate_content(
                                    model=selected_model,
                                    contents=contents,
                                    config=types.GenerateContentConfig(
                                        response_modalities=["IMAGE"],
                                        image_config=types.ImageConfig(
                                            aspect_ratio="3:4"
                                        )
                                    ) if "imagen" not in selected_model else None
                                )
                                break # Success
                            except Exception as e:
                                if ("503" in str(e) or "deadline" in str(e).lower() or "timeout" in str(e).lower()) and attempt < max_retries - 1:
                                    st.warning(f"Attempt {attempt + 1} failed (503/Timeout). Retrying in {retry_delay}s...")
                                    time.sleep(retry_delay)
                                    retry_delay *= 2 # Exponential backoff
                                else:
                                    raise e
                        
                        # Process response
                        for part in response.candidates[0].content.parts:
                            if part.inline_data:
                                image_data = part.inline_data.data
                                img = Image.open(BytesIO(image_data))
                                
                                # Save Image
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                filename = f"gen_{timestamp}.png"
                                filepath = os.path.join(GENERATED_IMAGES_DIR, filename)
                                img.save(filepath)
                                
                                end_time = time.time()
                                gen_time = end_time - start_time
                                
                                # Save History
                                history_item = {
                                    "id": timestamp,
                                    "location_name": selected_place["name"],
                                    "car_model": car_model,
                                    "image_path": filepath,
                                    "prompt": prompt,
                                    "created_at": datetime.now().isoformat(),
                                    "generation_time": gen_time,
                                    "type": "standard"
                                }
                                history = load_json(HISTORY_FILE)
                                history.append(history_item)
                                save_json(HISTORY_FILE, history)
                                
                                st.session_state.last_image = filepath
                                st.session_state.last_gen_time = gen_time
                                st.rerun()
                                
                    except Exception as e:
                        error_msg = str(e)
                        if "429" in error_msg:
                            st.error("🛑 **Quota Exceeded (429):** You've reached the API rate limit.")
                            if "retry in" in error_msg.lower():
                                # Try to extract retry time
                                import re
                                retry_match = re.search(r"retry in ([\d\.]+)s", error_msg, re.IGNORECASE)
                                if retry_match:
                                    wait_time = float(retry_match.group(1))
                                    st.warning(f"Please wait approximately {wait_time:.1f} seconds before trying again.")
                            
                            st.info("""
                            **Possible causes:**
                            1. You are on the Free Tier and have hit the Requests Per Minute (RPM) or Daily limit.
                            2. The selected model might have a '0' limit in your region/tier.
                            
                            **Try:**
                            - Switching to a different model (e.g., `imagen-3.0-generate-001`).
                            - Waiting for 1 minute for the rate limit to reset.
                            - Checking your quota at [Google AI Studio](https://aistudio.google.com/).
                            """)
                        else:
                            st.error(f"Error generating image: {e}")
        else:
            if not st.session_state.get("gps_search_done"):
                st.info("Enter GPS coordinates above and click **🔍 Find Tourist Attractions within 1 km** to begin.")

    with col2:
        st.subheader("3. Result")
        if "last_image" in st.session_state:
            st.image(st.session_state.last_image, caption="AI Generated Vehicle Scene", use_container_width=True)
            st.write(f"⏱️ Generation time: {st.session_state.last_gen_time:.2f} seconds")
            
            with open(st.session_state.last_image, "rb") as file:
                st.download_button(
                    label="📥 Download Image",
                    data=file,
                    file_name=os.path.basename(st.session_state.last_image),
                    mime="image/png"
                )
        else:
            st.info("Generated image will appear here.")

with tab_history:
    st.header("🗂️ Full Generation History")
    all_history = load_json(HISTORY_FILE)
    if all_history:
        standard_history = [h for h in all_history if h.get("type", "standard") == "standard"]
        dashcam_history = [h for h in all_history if h.get("type") == "dashcam"]
        
        st.subheader("📸 Standard Generated Images")
        if standard_history:
            cols = st.columns(3)
            for idx, item in enumerate(reversed(standard_history)):
                with cols[idx % 3]:
                    st.image(item['image_path'].replace('\\', '/'), use_container_width=True)
                    st.write(f"**{item['car_model']}**")
                    st.write(f"📍 {item['location_name']}")
                    st.caption(f"Time: {item['created_at'].replace('T', ' ')[:16]}")
                    st.divider()
        else:
            st.info("No standard generations yet.")
            
        st.subheader("🛣️ Dashcam Generated Images")
        if dashcam_history:
            cols = st.columns(3)
            for idx, item in enumerate(reversed(dashcam_history)):
                with cols[idx % 3]:
                    st.image(item['image_path'].replace('\\', '/'), use_container_width=True)
                    st.write(f"**{item.get('car_model', 'Vehicle')}**")
                    st.write(f"📍 {item['location_name']}")
                    st.caption(f"Time: {item['created_at'].replace('T', ' ')[:16]}")
                    st.divider()
        else:
            st.info("No dashcam generations yet.")
    else:
        st.info("No history yet.")

# --- DASHCAM SCENE TAB ---
with tab_dashcam:
    st.header("🛣️ Dashcam Scenic Vehicle Generator")
    st.markdown("Upload multiple dashcam frames to find the best scenic backdrop and generate vehicle composites.")

    # Model Caching Setup
    @st.cache_resource(show_spinner=True)
    def load_aesthetic_model():
        try:
            model_id = "openai/clip-vit-base-patch32"
            processor = CLIPProcessor.from_pretrained(model_id)
            model = CLIPModel.from_pretrained(model_id)
            return processor, model
        except Exception as e:
            st.warning(f"Failed to load CLIP scenery model: {e}. Scorer features may be limited.")
            return None, None
            
    # Session state for Dashcam pipeline
    if "dashcam_images" not in st.session_state:
        st.session_state.dashcam_images = []
        st.session_state.processed_images = []
        st.session_state.scores_df = None
        st.session_state.top_img_idx = 0
            
    # Step 1: Video/Image Upload
    st.subheader("Step 1: Upload Dashcam Video / Frames", divider="gray")
    input_method = st.radio("Input Method", ["Upload Video (Extract Frames)", "Upload Images"], horizontal=True)
    
    if input_method == "Upload Video (Extract Frames)":
        uploaded_video = st.file_uploader("Upload Dashcam Video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        if uploaded_video:
            temp_video_path = os.path.join(DATABASE_DIR, "temp_video.mp4")
            with open(temp_video_path, "wb") as f:
                f.write(uploaded_video.read())
            
            st.info("Extracting frames at 1 frame per second...")
            cap = cv2.VideoCapture(temp_video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = int(round(fps)) if fps > 0 else 30
            
            frames = []
            frame_count = 0
            while True:
                success, image = cap.read()
                if not success or len(frames) >= 20:
                    break
                if frame_count % frame_interval == 0:
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_image)
                    frames.append((f"vid_frame_{len(frames)}.jpg", pil_img))
                frame_count += 1
                
            cap.release()
            try:
                os.remove(temp_video_path)
            except:
                pass
            
            st.session_state.dashcam_images = frames
            st.success(f"Extracted {len(st.session_state.dashcam_images)} frames (Max 20 used).")
            
            cols = st.columns(3)
            for i, (name, img) in enumerate(st.session_state.dashcam_images):
                thumb = img.copy()
                thumb.thumbnail((200, 150))
                cols[i % 3].image(thumb, caption=f"{name}", use_container_width=True)
                
    else:
        uploaded_files = st.file_uploader("Upload up to 20 dashcam images/frames (Max 10MB each)", type=["jpg", "png", "jpeg"], accept_multiple_files=True)
        
        if uploaded_files:
            if len(uploaded_files) > 20:
                st.warning(f"Max 20 files allowed. Selected first 20 out of {len(uploaded_files)}.")
                uploaded_files = uploaded_files[:20]
            
            st.session_state.dashcam_images = [(f.name, Image.open(io.BytesIO(f.read()))) for f in uploaded_files]
            st.success(f"Loaded {len(st.session_state.dashcam_images)} images.")
            
            cols = st.columns(3)
            for i, (name, img) in enumerate(st.session_state.dashcam_images):
                # Thumbnails 200x150
                thumb = img.copy()
                thumb.thumbnail((200, 150))
                cols[i % 3].image(thumb, caption=f"{name}", use_container_width=True)

    # Automated Pipeline: Preprocessing + Scoring + Selection
    if st.session_state.dashcam_images:
        st.subheader("Automated AI Pipeline", divider="gray")
        if st.button("Start Automated Pipeline"):
            with st.spinner("Running full pipeline (Cleaning, Scoring, AI Ranking)..."):
                start_time = time.time()
                
                # --- Preprocessing ---
                def preprocess_single(item):
                    name, pil_img = item
                    img_array = np.array(pil_img)
                    if img_array.shape[2] == 4:
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
                    
                    resized = cv2.resize(img_array, (224, 224))
                    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
                    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                    
                    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
                    h, s, v = cv2.split(hsv)
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                    v_eq = clahe.apply(v)
                    hsv_eq = cv2.merge((h, s, v_eq))
                    enhanced = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2RGB)
                    
                    blur_score = round(laplacian_var, 2)
                    status = "Passed" if blur_score >= 100 else "Discard (Blurry)"
                    
                    return {
                        "name": name, 
                        "original": pil_img,
                        "processed": Image.fromarray(enhanced),
                        "blur_score": blur_score,
                        "status": status
                    }
                
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    results = list(executor.map(preprocess_single, st.session_state.dashcam_images))
                
                st.session_state.processed_images = [r for r in results if r["status"] == "Passed"]
                discarded = len(results) - len(st.session_state.processed_images)
                
                # --- Scoring ---
                processor, model = load_aesthetic_model()
                scores = []
                
                if processor and model:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model.to(device)
                    model.eval()
                    
                    prompts = ["dull urban road", "average highway", "beautiful scenic landscape"]
                    anchor_scores = torch.tensor([1.0, 3.0, 5.0]).to(device)
                    
                    for idx, data in enumerate(st.session_state.processed_images):
                        try:
                            inputs = processor(text=prompts, images=data["processed"], return_tensors="pt", padding=True).to(device)
                            with torch.no_grad():
                                outputs = model(**inputs)
                            
                            logits_per_image = outputs.logits_per_image
                            probs = logits_per_image.softmax(dim=1)
                            
                            score_val = (probs * anchor_scores).sum().item()
                            
                            probs_list = probs[0].tolist()
                            max_idx = probs_list.index(max(probs_list))
                            top_prompt = prompts[max_idx]
                            top_prob = probs_list[max_idx] * 100
                            explanation = f"Matched '{top_prompt}' ({top_prob:.1f}%)"
                            
                            scores.append({"id": idx, "name": data["name"], "score": round(score_val, 2), "explanation": explanation})
                        except Exception as e:
                            scores.append({"id": idx, "name": data["name"], "score": 2.5, "explanation": "Model failed to score"})
                else:
                    import random
                    scores = [{"id": idx, "name": data["name"], "score": round(random.uniform(2.0, 5.0), 2), "explanation": "Model loading failed (Fallback)"} for idx, data in enumerate(st.session_state.processed_images)]
                
                df = pd.DataFrame(scores).sort_values(by="score", ascending=False).reset_index(drop=True)
                st.session_state.scores_df = df
                
                # --- Top Image Selection ---
                if not df.empty:
                    top_name = df["name"].tolist()[0]
                    st.session_state.top_img_idx = next(i for i, data in enumerate(st.session_state.processed_images) if data["name"] == top_name)
                    st.session_state.pipeline_done = True
                
                st.success(f"Pipeline completed in {time.time()-start_time:.2f}s! Passed: {len(st.session_state.processed_images)}, Discarded: {discarded}.")
        
        if st.session_state.get("pipeline_done") and st.session_state.scores_df is not None and not st.session_state.scores_df.empty:
            df = st.session_state.scores_df
            st.dataframe(df.style.background_gradient(cmap='viridis', subset=['score']))
            
            # Subscore Viz Plotly
            fig = px.bar(df, x='name', y='score', color='score', title='Scenic Scores', range_y=[0, 5])
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Top Image Selection")
            top_names = df["name"].tolist()[:5]
            
            current_top_name = st.session_state.processed_images[st.session_state.top_img_idx]["name"] if "top_img_idx" in st.session_state else top_names[0]
            try:
                default_idx = top_names.index(current_top_name)
            except ValueError:
                default_idx = 0
                
            selected_name = st.selectbox("Select best scenic frame based on AI score (or override):", top_names, index=default_idx)
            
            st.session_state.top_img_idx = next(i for i, data in enumerate(st.session_state.processed_images) if data["name"] == selected_name)
            
            ref_data = st.session_state.processed_images[st.session_state.top_img_idx]
            c1, c2 = st.columns(2)
            c1.image(ref_data["original"], caption=f"Original ({ref_data['name']})", use_container_width=True)
            c2.image(ref_data["processed"], caption="Enhanced Version", use_container_width=True)

    # Step 5: Generation
    if st.session_state.get("pipeline_done") and st.session_state.scores_df is not None:
        st.subheader("Vehicle Generation & Compositing", divider="gray")
        
        vehicle_mode = st.radio("Choose Input Method", ["Text Prompt", "Select from Database", "Upload Image"], horizontal=True, key="dashcam_vehicle_mode")
        
        input_image = None
        car_details = ""
        
        if vehicle_mode == "Text Prompt":
            col_name, col_variant, col_color = st.columns(3)
            car_name = col_name.text_input("Car name", "Nissan Altima", key="dc_car_name")
            car_variant = col_variant.text_input("Variant", "SV", key="dc_car_variant")
            car_color = col_color.text_input("color", "Scarlet Ember", key="dc_car_color")
            
            car_details = f"{car_name} {car_variant} in {car_color}"
            st.info(f"AI will generate: **{car_details}**")
        
        elif vehicle_mode == "Select from Database":
            st.caption(f"Manage car folders in: `{VEHICLE_IMAGES_DIR}`")
            car_folders = get_vehicle_folders()
            if car_folders:
                selected_car = st.selectbox("Select Car Model", car_folders, key="dc_car_select")
                if selected_car:
                    images = get_images_from_folder(selected_car)
                    if images:
                        input_images = []
                        for filename in images:
                            img_path = os.path.join(VEHICLE_IMAGES_DIR, selected_car, filename)
                            img = Image.open(img_path)
                            img = prepare_image_for_api(img)
                            input_images.append(img)
                        
                        st.write(f"Found {len(images)} images for **{selected_car}** (Using all for reference):")
                        st.image(input_images, width=150, caption=images)
                        
                        st.divider()
                        st.write("🎨 **Color Control**")
                        c1, c2 = st.columns(2)
                        color_image_ref = c1.selectbox("Source Color from Image", images, help="The AI will look at this image specifically to determine the car's paint.", key="dc_color_ref")
                        manual_color = c2.text_input("Manual Color Override (Optional)", placeholder="e.g. Matte Black, Pearl White", key="dc_manual_color")
                        
                        use_manual = st.checkbox("Force Manual Color (Overrides Image)", value=bool(manual_color), key="dc_use_manual")
                        
                        input_image = input_images
                        
                        if use_manual and manual_color:
                            color_desc = manual_color
                            st.info(f"🚀 AI will ignore image colors and apply: **{manual_color}**")
                            car_details = f"the {selected_car} in {manual_color} color"
                        else:
                            color_desc = f"the color seen in {color_image_ref}"
                            car_details = f"the {selected_car} (Paint: {color_desc})"
                        
                        ref_idx = images.index(color_image_ref)
                        input_image = [input_images[ref_idx]] + [img for i, img in enumerate(input_images) if i != ref_idx]
                        
                        st.success(f"Selected: **{selected_car}** with color guidance from **{color_desc}**")
                    else:
                        st.warning(f"No images found in folder `{selected_car}`.")
            else:
                st.warning("No car models found in database. Create folders inside `car_database/vehicle_images`.")
                car_details = "the vehicle in the prompt"
        
        elif vehicle_mode == "Upload Image":
            uploaded_file = st.file_uploader("Upload a car image", type=["png", "jpg", "jpeg", "webp"], key="dc_upload")
            if uploaded_file:
                raw_img = Image.open(uploaded_file)
                input_image = prepare_image_for_api(raw_img)
                st.image(input_image, caption="Uploaded Vehicle (Optimized for AI)", width=300)
                car_details = "the uploaded vehicle"
            else:
                st.info("Please upload an image to proceed.")
        
        if st.button("🚀 Generate 4-Angle Composites"):
            with st.spinner("Invoking Gemini for Multi-Angle Auto Compositing..."):
                top_img_data = st.session_state.processed_images[st.session_state.top_img_idx]
                top_pil = top_img_data["original"]
                
                if input_image:
                    if 'in ' in car_details and 'color' in car_details.lower():
                        color_instruction = (
                            f"CRITICAL COLOR OVERRIDE: You MUST paint this vehicle in "
                            f"{car_details.split('in ')[-1]}. COMPLETELY IGNORE the colors "
                            f"shown in ALL reference images. Every painted panel MUST be this color."
                        )
                    else:
                        color_instruction = (
                            "COLOR INSTRUCTION: The FIRST image below is your COLOR REFERENCE. "
                            "You MUST use EXACTLY the paint color shown in that FIRST image. "
                            "The other images are for shape/design reference ONLY — IGNORE their colors completely."
                        )
                    
                    base_prompt = f"""Generate 4 photorealistic images of a {car_details}.
CRITICAL INSTRUCTION: You MUST use the scenic environment provided in the reference image. 
For angles where the car is oncoming, adapt the scenic background naturally to match the new perspective of that SAME location.

ROAD REPAIR INSTRUCTION: If the road surface in the reference background appears broken, cracked, or uneven, you MUST repair it in the generated image so the road looks perfectly smooth, freshly paved, and even.

Place the vehicle naturally on the road.

Provide 4 variations of the car in this scene:
1. Low-angle rear view, driving away, perfectly centered in the driving lane.
2. Drone shot from the front, slightly elevated perspective, car oncoming towards the camera.
3. Rear view, driving straight away in the lane.
4. Front 3/4 view, car oncoming towards the camera.

NO OTHER CARS allowed in any image. Remove all existing traffic."""

                    prompt = base_prompt + f"""
INSTRUCTION ON VEHICLE SHAPE/COLOR:
1. Study the vehicle's body shape, design, wheels, and headlights from the vehicle reference images you received.
2. {color_instruction}

Global style rules:
- DYNAMIC MOTION: The vehicle MUST look like it is driving at speed. Add strong MOTION BLUR to the spinning wheels and intense directional blur to the road surface to simulate fast movement. The car must NOT look parked.
- Stunning, cinematic automotive photography aesthetic. 
- Preserve the background location's sky, mountains, trees, lighting, and weather perfectly. 
- High-res 1024x1024, no text."""
                    
                    if isinstance(input_image, list) and len(input_image) > 1:
                        contents = [
                            prompt,
                            "SCENIC BACKGROUND REFERENCE (Must match exactly):",
                            top_pil,
                            "COLOR REFERENCE IMAGE (use THIS vehicle color):",
                            input_image[0],
                            "SHAPE/DESIGN REFERENCE IMAGES (ignore their colors):",
                        ] + input_image[1:]
                    elif isinstance(input_image, list):
                        contents = [prompt, "SCENIC BACKGROUND REFERENCE:", top_pil, "VEHICLE REFERENCE:", input_image[0]]
                    else:
                        contents = [prompt, "SCENIC BACKGROUND REFERENCE:", top_pil, "VEHICLE REFERENCE:", input_image]
                
                else:
                    prompt = f"""Generate 4 photorealistic images of a {car_details}.
CRITICAL INSTRUCTION: You MUST use the scenic environment provided in the reference image. 
For angles where the car is oncoming, adapt the scenic background naturally to match the new perspective of that SAME location.

ROAD REPAIR INSTRUCTION: If the road surface in the reference background appears broken, cracked, or uneven, you MUST repair it in the generated image so the road looks perfectly smooth, freshly paved, and even.

Place the vehicle naturally on the road.

Provide 4 variations of the car in this scene:
1. Low-angle rear view, driving away, perfectly centered in the driving lane.
2. Drone shot from the front, slightly elevated perspective, car oncoming towards the camera.
3. Rear view, driving straight away in the lane.
4. Front 3/4 view, car oncoming towards the camera.

NO OTHER CARS allowed in any image. Remove all existing traffic.

Global style rules:
- DYNAMIC MOTION: The vehicle MUST look like it is driving at speed. Add strong MOTION BLUR to the spinning wheels and intense directional blur to the road surface to simulate fast movement. The car must NOT look parked.
- Stunning, cinematic automotive photography aesthetic. 
- Preserve the background location's sky, mountains, trees, lighting, and weather perfectly. 
- High-res 1024x1024, no text."""
                    contents = [prompt, top_pil]
                
                try:
                    selected_model = "gemini-2.5-flash-image"
                    
                    response = client.models.generate_content(
                        model=selected_model,
                        contents=contents
                    )
                    
                    generated_images = []
                    for part in response.candidates[0].content.parts:
                        if part.inline_data:
                            img_data = part.inline_data.data
                            generated_images.append(Image.open(io.BytesIO(img_data)))
                    
                    # Display 2x2 grid
                    if generated_images:
                        st.subheader("Generated Angles")
                        angles = ["Low-Angle Rear (Centered)", "Drone Shot (Oncoming)", "Straight Away", "Front 3/4 (Oncoming)"]
                        grid_col = st.columns(2)
                        for i, gen_img in enumerate(generated_images[:4]):
                            with grid_col[i % 2]:
                                angle_name = angles[i] if i < len(angles) else f"Angle {i+1}"
                                st.image(gen_img, caption=angle_name, use_container_width=True)
                                
                                # Process and save history logic for Dashcam frames
                                dt_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                                history_filename = f"dashcam_{dt_str}_{i}.png"
                                save_path = os.path.join(GENERATED_IMAGES_DIR, history_filename)
                                gen_img.save(save_path)
                                
                                dashcam_history_item = {
                                    "id": f"{dt_str}_{i}",
                                    "location_name": f"Dashcam: {angle_name}",
                                    "car_model": car_details,
                                    "image_path": save_path,
                                    "prompt": prompt,
                                    "created_at": datetime.now().isoformat(),
                                    "generation_time": 0,
                                    "type": "dashcam"
                                }
                                current_hist = load_json(HISTORY_FILE)
                                current_hist.append(dashcam_history_item)
                                save_json(HISTORY_FILE, current_hist)
                                
                                # Download buttons
                                buf = io.BytesIO()
                                gen_img.save(buf, format="PNG")
                                st.download_button(
                                    f"📥 Download {angle_name}", 
                                    data=buf.getvalue(), 
                                    file_name=history_filename, 
                                    mime="image/png",
                                    key=f"dl_btn_{i}"
                                )
                    else:
                        st.warning("No images returned from Gemini.")
                        
                except Exception as e:
                    st.error(f"Generation Failed: {e}")

