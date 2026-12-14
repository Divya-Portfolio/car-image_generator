# ITK Vehicle Scene Image Generator

An AI-powered automotive photography proof of concept built with Streamlit. Give it a GPS location and a vehicle and it generates a photorealistic image of that car at a nearby landmark. A second pipeline turns dashcam footage into scenic, multi-angle vehicle composites.

## Features

- **GPS to landmarks**: enter latitude/longitude and Azure OpenAI suggests tourist attractions within 1 km, sorted by popularity.
- **Flexible vehicle input**: type a prompt (model, variant, colour), pick from a local vehicle database with reference images, or upload your own photo. Optional colour override.
- **Scene generation**: Google Gemini (`gemini-2.5-flash-image`) places the vehicle at the landmark with matching lighting, shadows and reflections.
- **Dashcam scenic pipeline**: upload a video (frames extracted at 1 FPS) or up to 20 images. Blurry frames are filtered with OpenCV, remaining frames are scored for scenic beauty with OpenAI CLIP, and the best frame (or a manual pick) becomes the background.
- **4-angle composites**: generates a 2x2 grid with rear view, drone shot, straight away and front 3/4 oncoming.
- **History**: every generation is saved and browsable, for both standard and dashcam modes.

## How it works

```
GPS + vehicle input -> Azure OpenAI (landmarks) -> Gemini image model -> result + history

Dashcam video/images -> preprocess (blur filter) -> CLIP scenic scoring
                     -> best frame -> Gemini (4 angles) -> 2x2 composite
```

Modular single-app architecture: Streamlit UI, a local folder-based vehicle and location database (JSON + reference images), and external AI APIs for generation.

## Tech stack

Python, Streamlit, Google Gemini (`google-genai`), Azure OpenAI, PyTorch + Hugging Face Transformers (CLIP), OpenCV, Plotly, Pandas, Pillow

## Getting started

```bash
git clone https://github.com/Divya-Portfolio/car-image_generator.git
cd car-image_generator
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```env
GEMINI_API_KEY=your_gemini_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your_azure_key
AZURE_OPENAI_DEPLOYMENT_NAME=your_deployment
AZURE_OPENAI_API_VERSION=2024-02-01
```

Run the app:

```bash
streamlit run app.py
```

Open http://localhost:8501. To use the vehicle database, add one folder per model under `car_database/vehicle_images/` containing reference photos.

## Project structure

```
app.py              # Streamlit app: generation, dashcam pipeline, history
car_database/       # locations.json, vehicles.json (images and history are git-ignored)
requirements.txt
```

## Future scope

- Real-time GPS from the vehicle and automatic generation at scenic spots
- In-cabin expression capture, style presets, video generation
- HMI / infotainment, Android Auto and CarPlay integration
- Azure deployment (App Service, Functions, Blob Storage, Cosmos DB)
- Agentic workflow (location scout, style and curator agents) and RAG-enhanced prompts

## Note

Developed as a proof of concept by ITK Engineering. Demo media and internal documents are intentionally not included in this repository.
