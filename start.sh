#!/bin/bash

# Jarvis LLM Service Startup Script

# Set default model (can be overridden with environment variable)
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen1.5-0.5B-Chat}"
export USE_4BIT="${USE_4BIT:-true}"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies if needed
if [ ! -f "venv/.installed" ]; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
    touch venv/.installed
fi

# Start the service
echo "Starting Jarvis LLM Service..."
echo "Model: $MODEL_NAME"
echo "4-bit quantization: $USE_4BIT"
echo "Service will be available at http://localhost:8000"
echo ""

uvicorn app:app --host 0.0.0.0 --port 8000

