# Jarvis LLM Web Service

A Python web service for running local LLM models offline using Hugging Face transformers. Built with FastAPI for easy deployment.

## Quick Start

The service is **pre-configured with Qwen/Qwen1.5-0.5B-Chat** (≈0.5B parameters) for very fast CPU inference:

```bash
cd /Users/garyjob/Applications/jarvis
./start.sh
```

The model will be downloaded automatically on first run, then cached for offline use. The service will be available at `http://localhost:8000`.

## Features

- 🚀 FastAPI-based REST API
- 🔒 Works completely offline (no internet required after initial model download)
- 💾 Supports 4-bit quantization for memory efficiency
- 🐳 Easy to deploy on Ubuntu servers
- 🔄 Hot-reload models without restarting the service
- 📦 Compatible with multiple Hugging Face models

## Model Configuration

### ✅ Currently Configured (Default Setup)

**Qwen/Qwen1.5-0.5B-Chat** – ultra-light instruct-tuned model that runs comfortably on CPU-only machines.
- ~0.5B parameters
- ~650 MB RAM (float32)
- Great for quick classification/summarisation tasks where latency matters
- Already configured as the default in the service

### 🔮 Future Options (For Later)

These models are earmarked for future use when you need more capability (requires more RAM and faster hardware):

**mistralai/Mistral-7B-Instruct-v0.2**
- ~7B parameters
- ~4 GB RAM with 4-bit quantization
- Excellent performance, better quality than TinyLlama
- To use: set `MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.2` and restart

**Qwen/Qwen2.5-7B-Instruct**
- ~7B parameters
- ~4 GB RAM with 4-bit quantization
- Apache 2.0 license, multilingual support
- To use: set `MODEL_NAME=Qwen/Qwen2.5-7B-Instruct` and restart

**microsoft/Phi-3-mini-4k-instruct**
- ~3.8B parameters
- ~2.5 GB RAM with 4-bit quantization (~7 GB float32)
- Balanced quality/performance when you have more headroom
- To use: set `MODEL_NAME=microsoft/Phi-3-mini-4k-instruct`

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the service (Qwen 0.5B Chat is already configured as default):**
```bash
python app.py
```

Or use the convenient startup script:
```bash
./start.sh
```

Or with uvicorn directly:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Note:** The first run will automatically download the Qwen 0.5B model from Hugging Face (requires internet). After the initial download, the model is cached locally and the service works completely offline.

### Optional: Switch to a Different Model

To use one of the larger models (TinyLlama, Phi-3, Mistral, bigger Qwen variants), set the environment variable:
```bash
export MODEL_NAME="mistralai/Mistral-7B-Instruct-v0.2"  # or TinyLlama/TinyLlama-1.1B-Chat-v1.0
export USE_4BIT="true"  # Use 4-bit quantization (recommended)
python app.py
```

## API Endpoints

### Health Check
```bash
GET /health
```

### Generate Text
```bash
POST /generate
Content-Type: application/json

{
  "prompt": "Explain quantum computing in simple terms",
  "max_length": 512,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 50
}
```

### Reload Model (Switch to Future Models)
```bash
POST /reload?model_name=mistralai/Mistral-7B-Instruct-v0.2
# or
POST /reload?model_name=Qwen/Qwen2.5-7B-Instruct
# or
POST /reload?model_name=microsoft/Phi-3-mini-4k-instruct
```

**Note:** This allows you to switch to the future models without restarting the service. The model will be downloaded on first use if not already cached.

## Example Usage

### Using curl:
```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the capital of France?",
    "max_length": 100
  }'
```

### Using Python:
```python
import requests

response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "Explain machine learning in one sentence",
        "max_length": 200,
        "temperature": 0.7
    }
)

print(response.json()["response"])
```

### Testing with Hit List DApp Remarks

To analyze DApp Remarks from your Google Sheet and determine what fields should be filled out:

```bash
# Test with a specific DApp Remark
python test_specific_remark.py "your dapp remark text here"

# Or test with multiple examples
python test_hitlist_analysis.py
```

Example:
```bash
python test_specific_remark.py "[2025-11-12T19:27:38.314Z | user] Marie the other staff mentioned that stephanie is still in Japan until this Friday. Perhaps it makes sense to schedule a call to her maybe next Monday at 10 o'clock in the morning California time."
```

This will analyze the remark and suggest which Hit List fields should be updated (Notes, Follow-up Date, Follow-up Time, Contact Person, Staff Names, etc.).

## Deployment on Ubuntu Server

1. **Install system dependencies:**
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv build-essential
```

2. **Clone and setup:**
```bash
cd /path/to/jarvis
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. **Run as a service (using systemd):**

Create `/etc/systemd/system/jarvis-llm.service`:
```ini
[Unit]
Description=Jarvis LLM Service
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/jarvis
Environment="PATH=/path/to/jarvis/venv/bin"
Environment="MODEL_NAME=Qwen/Qwen1.5-0.5B-Chat"
Environment="USE_4BIT=true"
ExecStart=/path/to/jarvis/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

4. **Start the service:**
```bash
sudo systemctl daemon-reload
sudo systemctl enable jarvis-llm
sudo systemctl start jarvis-llm
sudo systemctl status jarvis-llm
```

## Memory Requirements

### Current Setup
- **Qwen1.5-0.5B-Chat** (default): ~650 MB RAM (float32)

### Future Options
- **TinyLlama-1.1B-Chat**: ~1.2 GB RAM (float32), slightly higher quality
- **Phi-3-mini-4k-instruct**: ~2.5 GB RAM (4-bit), ~7 GB RAM (full precision)
- **Mistral-7B-Instruct**: ~4 GB RAM (4-bit), ~14 GB RAM (full precision)
- **Qwen2.5-7B-Instruct**: ~4 GB RAM (4-bit), ~14 GB RAM (full precision)

## Notes

- First run will download the model from Hugging Face (requires internet)
- After download, models are cached locally and work offline
- For GPU acceleration, ensure CUDA is installed
- 4-bit quantization significantly reduces memory usage with minimal quality loss

## License

This project is open source. Model licenses vary by model - check Hugging Face for specific model licenses.

