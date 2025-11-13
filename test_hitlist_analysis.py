"""
Test script to analyze DApp Remarks from Google Sheet and determine
what fields should be filled out or appended for the Hit List.
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8000"

# Example DApp Remarks from the Google Sheet
DAPP_REMARKS_EXAMPLES = [
    "Added via DApp on 2025-11-11T00:25:10.566Z by [user]. Added via DApp.",
    "[2025-11-11T23:26:17.509Z | user] Spoke with Liz she mentioned to call the owner Stephanie at her phone number at around 10 o'clock in the morning",
    "[2025-11-12T00:57:15+00:00 | Field Follow-up] Spoke with Liz; she advised calling owner Stephanie around 10am at the provided phone number.",
    "[2025-11-12T01:00:29+00:00] Staff Liz advised calling owner Stephanie around 10am.",
    "[2025-11-12T19:27:38.314Z | user] Marie the other staff mentioned that stephanie is still in Japan until this Friday. Perhaps it makes sense to schedule a call to her maybe next Monday at 10 o'clock in the morning California time."
]

# Available Hit List fields (based on the sheet structure)
HITLIST_FIELDS = [
    "Shop Name", "Status", "Priority", "Address", "City", "State", 
    "Shop Type", "Phone", "Website", "Email", "Instagram", "Notes",
    "Latitude", "Longitude", "Contact Person", "Follow-up Date", 
    "Follow-up Time", "Staff Names", "Calendar Link", "DApp Remarks"
]


def test_service_health():
    """Check if the service is running"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ Jarvis service is running")
            print(json.dumps(response.json(), indent=2))
            return True
        else:
            print(f"❌ Service returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to Jarvis service at http://localhost:8000")
        print("   Make sure the service is running: ./start.sh")
        return False
    except Exception as e:
        print(f"❌ Error checking service: {e}")
        return False


def analyze_dapp_remarks(dapp_remark: str):
    """Send DApp Remark to Jarvis for analysis"""
    
    prompt = f"""You are analyzing "DApp Remarks" from a Google Sheet for a "Hit List" of wellness shops and stores.

Available fields in the Hit List:
{', '.join(HITLIST_FIELDS)}

DApp Remark to analyze:
"{dapp_remark}"

Based on this DApp Remark, please identify:
1. What information is mentioned that could fill out existing fields?
2. What new information is mentioned that might need to be added to Notes or other fields?
3. Are there any follow-up actions or dates mentioned that should be recorded?
4. Are there any contact names (staff, owners, managers) mentioned?
5. Are there any phone numbers, addresses, or other contact details mentioned?

Provide a clear, structured analysis. Format your response as:
- Fields to Update: [list of field names]
- Suggested Values: [field: value pairs]
- New Notes to Add: [any additional notes]
- Follow-up Actions: [any follow-up dates/times/actions]
- Contact People Mentioned: [names of people]
- Key Insights: [summary of what should be done]
"""
    
    payload = {
        "prompt": prompt,
        "max_length": 800,
        "temperature": 0.3,  # Lower temperature for more focused analysis
        "top_p": 0.9
    }
    
    print(f"\n📤 Sending analysis request to Jarvis...")
    print(f"   DApp Remark: {dapp_remark[:100]}...")
    
    try:
        response = requests.post(
            f"{BASE_URL}/generate",
            json=payload,
            timeout=120  # Longer timeout for model inference
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ Analysis complete!")
            print(f"   Model: {result['model_name']}")
            print(f"   Device: {result['device']}")
            print(f"\n📋 Jarvis Analysis:")
            print("=" * 80)
            print(result['response'])
            print("=" * 80)
            return result['response']
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"❌ Error calling Jarvis: {e}")
        return None


def main():
    """Main test function"""
    print("🔍 Testing Jarvis Hit List Analysis")
    print("=" * 80)
    
    # Check service health
    if not test_service_health():
        sys.exit(1)
    
    # Test with a specific DApp Remark
    if len(sys.argv) > 1:
        # Use provided remark
        dapp_remark = " ".join(sys.argv[1:])
        print(f"\n📝 Analyzing provided DApp Remark...")
        analyze_dapp_remarks(dapp_remark)
    else:
        # Use example remarks
        print(f"\n📝 Analyzing example DApp Remarks from the sheet...")
        print(f"   Found {len(DAPP_REMARKS_EXAMPLES)} examples\n")
        
        for i, remark in enumerate(DAPP_REMARKS_EXAMPLES, 1):
            print(f"\n{'='*80}")
            print(f"Example {i}/{len(DAPP_REMARKS_EXAMPLES)}")
            print(f"{'='*80}")
            analyze_dapp_remarks(remark)
            
            if i < len(DAPP_REMARKS_EXAMPLES):
                input("\nPress Enter to continue to next example...")
    
    print("\n✅ Test complete!")


if __name__ == "__main__":
    main()

