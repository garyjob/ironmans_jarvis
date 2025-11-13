"""
Quick test for a specific DApp Remark from the Google Sheet.
Usage: python test_specific_remark.py "your dapp remark text here"
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8000"

# The specific DApp Remark from submission ID: 5f15fb03-cb19-4983-8d94-31be4e9a3956
# Based on the sheet, this appears to be one of the remarks about Earth Impact shop

HITLIST_FIELDS = [
    "Shop Name", "Status", "Priority", "Address", "City", "State", 
    "Shop Type", "Phone", "Website", "Email", "Instagram", "Notes",
    "Latitude", "Longitude", "Contact Person", "Follow-up Date", 
    "Follow-up Time", "Staff Names", "Calendar Link", "DApp Remarks"
]

def analyze_remark(remark_text):
    """Analyze a DApp Remark and suggest field updates"""
    
    prompt = f"""Analyze this "DApp Remark" from a wellness shop Hit List Google Sheet and determine what fields should be filled out or updated.

Available Hit List fields: {', '.join(HITLIST_FIELDS)}

DApp Remark:
"{remark_text}"

Analyze and provide:
1. Which existing fields should be updated with information from this remark?
2. What specific values should be entered in those fields?
3. Should any new notes be added to the Notes field?
4. Are there follow-up dates, times, or actions mentioned?
5. Are there contact person names (staff, owners, managers) mentioned?

Format your response clearly with specific field names and suggested values."""

    payload = {
        "prompt": prompt,
        "max_length": 200,  # Further reduced for CPU - will be truncated to 256 anyway
        "temperature": 0.1,  # Very low temperature (almost greedy)
        "top_p": 0.9,
        "use_greedy": True  # Use greedy decoding for fastest CPU inference
    }
    
    print("🔍 Analyzing DApp Remark with Jarvis...")
    print(f"📝 Remark: {remark_text[:150]}...\n")
    
    try:
        print("⏳ Processing... (first run downloads the model; afterwards responses return in a few seconds)")
        response = requests.post(f"{BASE_URL}/generate", json=payload, timeout=300)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Analysis Complete\n")
            print("=" * 80)
            print("JARVIS ANALYSIS:")
            print("=" * 80)
            print(result['response'])
            print("=" * 80)
            print(f"\nModel: {result['model_name']} | Device: {result['device']}")
            return result['response']
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Jarvis service at http://localhost:8000")
        print("   Make sure the service is running:")
        print("   cd /Users/garyjob/Applications/jarvis && ./start.sh")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        remark = " ".join(sys.argv[1:])
        analyze_remark(remark)
    else:
        # Test with example from Earth Impact
        example_remark = "[2025-11-12T19:27:38.314Z | user] Marie the other staff mentioned that stephanie is still in Japan until this Friday. Perhaps it makes sense to schedule a call to her maybe next Monday at 10 o'clock in the morning California time."
        print("Using example DApp Remark from Earth Impact shop...\n")
        analyze_remark(example_remark)

