"""
Jarvis LLM Web Service
A FastAPI-based web service for running local LLM models offline.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch
from typing import Optional
import os
import warnings

# Suppress flash-attention warning (it's just informational)
warnings.filterwarnings("ignore", message=".*flash-attention.*")

DEFAULT_MODEL_NAME = "Qwen/Qwen1.5-0.5B-Chat"
DEFAULT_SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "You are a helpful AI assistant.")

app = FastAPI(title="Jarvis LLM Service", version="1.0.0")

# Global variables for model and tokenizer
model = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"


class PromptRequest(BaseModel):
    prompt: str
    max_length: Optional[int] = 256  # Reduced default for faster CPU inference
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50
    use_greedy: Optional[bool] = False  # Greedy decoding is faster on CPU


class PromptResponse(BaseModel):
    response: str
    model_name: str
    device: str
    
    class Config:
        protected_namespaces = ()


def load_model(model_name: str = DEFAULT_MODEL_NAME):
    """
    Load the LLM model and tokenizer optimized for CPU.
    Uses 8-bit quantization for faster CPU inference.
    """
    global model, tokenizer
    
    print(f"Loading model: {model_name}")
    print(f"Device: {device}")
    print("Optimizing for CPU inference...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # For CPU, use 8-bit quantization (faster than full precision)
    # For CUDA, use 4-bit quantization
    use_4bit = os.getenv("USE_4BIT", "true").lower() == "true"
    use_8bit_cpu = os.getenv("USE_8BIT_CPU", "false").lower() == "true"
    
    if use_4bit and device == "cuda":
        # GPU: Use 4-bit quantization
        from transformers import BitsAndBytesConfig
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
    elif use_8bit_cpu and device == "cpu":
        # BitsAndBytes kernels are CUDA-only; fall back to float32 on CPU
        print("CPU 8-bit quantization requested but not supported; using float32 instead")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
    else:
        # Full precision fallback
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16,
            low_cpu_mem_usage=True
        )
        model.to(device)
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Optimize model for inference (CPU)
    if device == "cpu":
        model.eval()  # Set to evaluation mode
    
    print(f"Model loaded successfully on {device}")
    return model, tokenizer


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
    load_model(model_name)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "model_loaded": model is not None,
        "device": device
    }


@app.get("/health")
async def health():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device,
        "model_name": os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
    }


@app.post("/generate", response_model=PromptResponse)
async def generate_text(request: PromptRequest):
    """
    Generate text from a prompt using the loaded LLM model.
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Format prompt based on model type
        model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
        
        if "phi-3" in model_name.lower():
            # Phi-3 format
            messages = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": request.prompt}
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        elif "qwen" in model_name.lower():
            # Qwen chat models expect a system message and user turn
            messages = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": request.prompt}
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        elif "mistral" in model_name.lower() or "llama" in model_name.lower():
            # Mistral/Llama format
            messages = [
                {"role": "user", "content": request.prompt}
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # Default format
            formatted_prompt = request.prompt
        
        # Tokenize
        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(device)
        
        # Optimize generation for CPU - use greedy decoding if requested (faster)
        # For CPU, greedy decoding or low temperature sampling is faster
        if request.use_greedy or (device == "cpu" and request.temperature < 0.1):
            # Greedy decoding (fastest for CPU)
            generation_config = GenerationConfig(
                max_new_tokens=min(request.max_length, 256),  # Limit tokens for CPU
                do_sample=False,  # Greedy decoding
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        else:
            # Sampling with optimized settings for CPU
            generation_config = GenerationConfig(
                max_new_tokens=min(request.max_length, 256),  # Limit tokens for CPU
                temperature=min(request.temperature, 0.8),  # Lower max temp for CPU
                top_p=request.top_p,
                top_k=min(request.top_k, 40),  # Lower top_k for faster CPU
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Optimize token length for CPU
        max_input_length = min(inputs['input_ids'].shape[1], 1024)  # Limit input length
        if inputs['input_ids'].shape[1] > max_input_length:
            inputs['input_ids'] = inputs['input_ids'][:, -max_input_length:]
            if 'attention_mask' in inputs:
                inputs['attention_mask'] = inputs['attention_mask'][:, -max_input_length:]
        
        # Use inference_mode for better CPU performance (includes no_grad)
        with torch.inference_mode():
            # For CPU, use simple greedy decoding - fastest option
            if device == "cpu":
                outputs = model.generate(
                    **inputs,
                    generation_config=generation_config,
                    num_beams=1  # No beam search (faster)
                )
            else:
                outputs = model.generate(
                    **inputs,
                    generation_config=generation_config,
                    num_beams=1,
                    early_stopping=True
                )
        
        # Decode response
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the new generated part (remove the prompt)
        if formatted_prompt in generated_text:
            response = generated_text[len(formatted_prompt):].strip()
        else:
            response = generated_text.strip()
        
        return PromptResponse(
            response=response,
            model_name=model_name,
            device=device
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


@app.post("/reload")
async def reload_model(model_name: Optional[str] = None):
    """
    Reload the model (useful for switching models without restarting the service).
    """
    global model, tokenizer
    
    if model_name is None:
        model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
    
    try:
        # Clear existing model from memory
        if model is not None:
            del model
            del tokenizer
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        load_model(model_name)
        return {"status": "success", "model": model_name}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reload error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

