# test_kotak_neo.py
"""
Test script for Kotak Neo integration
"""

import sys
import json
from datetime import datetime

print("="*70)
print("Kotak Neo Integration Test")
print("="*70)

# Test 1: Import
print("\n[1/5] Testing imports...")
try:
    from trading.kotak_neo_connector import KotakNeoConnector, KotakNeoPaperTrading
    print("✅ Imports successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Paper trading
print("\n[2/5] Testing paper trading...")
try:
    paper = KotakNeoPaperTrading()
    
    # Test price fetch
    price = paper.get_ltp('RELIANCE')
    print(f"   Paper price RELIANCE: ₹{price:.2f}")
    
    # Test order
    order = paper.place_order('RELIANCE', 10, 'B', 'MKT')
    print(f"   Paper order: {order}")
    
    print("✅ Paper trading works")
except Exception as e:
    print(f"❌ Paper trading failed: {e}")

# Test 3: Credentials
print("\n[3/5] Checking credentials...")
if not os.path.exists('./kotak_credentials.json'):
    print("⚠️ No credentials file found. Run setup_kotak_neo.py first.")
else:
    with open('./kotak_credentials.json', 'r') as f:
        creds = json.load(f)
        print(f"✅ Credentials loaded for: {creds.get('mobile_number', 'unknown')}")

# Test 4: UAT connection (if credentials exist)
print("\n[4/5] Testing UAT connection...")
if os.path.exists('./kotak_credentials.json'):
    try:
        with open('./kotak_credentials.json', 'r') as f:
            creds = json.load(f)
        
        connector = KotakNeoConnector(
            consumer_key=creds['consumer_key'],
            consumer_secret=creds['consumer_secret'],
            mobile_number=creds['mobile_number'],
            mpin=creds['mpin'],
            totp_secret=creds.get('totp_secret'),
            ucc=creds['ucc'],
            environment='uat'
        )
        
        if connector.login():
            print("✅ UAT connection successful")
            
            # Test LTP
            ltp = connector.get_ltp('RELIANCE')
            print(f"   REAL LTP (UAT): ₹{ltp:.2f}" if ltp else "   Could not fetch LTP")
            
            connector.logout()
        else:
            print("❌ UAT connection failed")
            
    except Exception as e:
        print(f"❌ UAT test failed: {e}")
else:
    print("   Skipping (no credentials)")

print("\n" + "="*70)
print("✅ Tests complete!")
print("="*70)
print("\nTo run paper trading:")
print("python run_kotak_trading.py --paper")
print("\nTo test in UAT:")
print("python run_kotak_trading.py --uat")
print("\nTo go live (after testing):")
print("python run_kotak_trading.py --live")