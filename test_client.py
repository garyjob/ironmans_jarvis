"""
Simple test client for the Jarvis LLM service
"""

import requests
import json

BASE_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()


def test_generate(prompt: str):
    """Test text generation"""
    payload = {
        "prompt": prompt,
        "max_length": 200,
        "temperature": 0.7,
        "top_p": 0.9
    }
    
    print(f"Prompt: {prompt}")
    print("Generating response...")
    
    response = requests.post(f"{BASE_URL}/generate", json=payload)
    
    if response.status_code == 200:
        result = response.json()
        print(f"\nResponse ({result['model_name']} on {result['device']}):")
        print(result["response"])
        print()
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        print()


if __name__ == "__main__":
    # Test health
    try:
        test_health()
        
        # Test generation
        test_generate("What is artificial intelligence?")
        test_generate("Write a haiku about coding.")
        
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the service.")
        print("Make sure the service is running on http://localhost:8000")
    except Exception as e:
        print(f"Error: {e}")

