#!/usr/bin/env python3
"""
Test script for Neural Behavior Predictor Pipeline
Sends sample events and displays the output
"""
import requests
import json
from datetime import datetime

BASE_URL = "http://localhost:8010"

def test_pipeline():
    """Test the full pipeline with sample data"""
    
    # Sample events - you can modify this
    payload = {
        "events": [
            {
                "user_id": "user_123",
                "ts": 1704067200,
                "url": "https://example.com/products/shoes"
            },
            {
                "user_id": "user_123",
                "ts": 1704067260,
                "url": "https://example.com/products/jackets"
            },
            {
                "user_id": "user_123",
                "ts": 1704067320,
                "url": "https://example.com/checkout"
            }
        ]
    }
    
    print("=" * 80)
    print("TESTING NEURAL BEHAVIOR PREDICTOR PIPELINE")
    print("=" * 80)
    print(f"\n📤 Sending {len(payload['events'])} events to pipeline...")
    print(f"\nPayload:")
    print(json.dumps(payload, indent=2))
    
    try:
        # Send request to /pipeline
        response = requests.post(
            f"{BASE_URL}/pipeline",
            json=payload,
            timeout=30
        )
        
        print(f"\n✅ Response Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("\n" + "=" * 80)
            print("📊 PIPELINE OUTPUT")
            print("=" * 80)
            print(json.dumps(data, indent=2))
            
            # Extract key results
            if isinstance(data, dict):
                print("\n" + "=" * 80)
                print("🎯 KEY INSIGHTS")
                print("=" * 80)
                for key, value in data.items():
                    if key not in ['raw_events']:
                        print(f"  • {key}: {value}")
        else:
            print(f"\n❌ Error: {response.text}")
    
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to server at localhost:8010")
        print("   Make sure the server is running: python start_server.py")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")

def check_health():
    """Check if server is running"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ Server is running and healthy")
            return True
    except:
        pass
    print("❌ Server is not running")
    return False

def get_stats():
    """Get pipeline statistics"""
    try:
        response = requests.get(f"{BASE_URL}/stats", timeout=5)
        if response.status_code == 200:
            print("\n📈 PIPELINE STATISTICS")
            print("=" * 80)
            data = response.json()
            print(json.dumps(data, indent=2))
    except:
        print("Could not retrieve statistics")

if __name__ == "__main__":
    # Check if server is healthy first
    if check_health():
        test_pipeline()
        get_stats()
    else:
        print("\n💡 Start the server first:")
        print("   cd d:\\neural_behaviour_predictor")
        print("   python start_server.py")
