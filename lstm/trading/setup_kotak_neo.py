# setup_kotak_neo.py
"""
Setup script for Kotak Neo API integration
"""

import os
import sys
import subprocess
import json

def main():
    print("\n" + "="*70)
    print("Kotak Neo API Setup")
    print("="*70)
    
    # Step 1: Install required packages
    print("\n📦 Step 1: Installing required packages...")
    packages = [
        "git+https://github.com/Kotak-Neo/Kotak-neo-api-v2.git@v2.0.1#egg=neo_api_client",
        "pyotp",
        "pandas",
        "numpy",
        "torch"
    ]
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"   ✅ Installed: {package}")
        except:
            print(f"   ⚠️ Failed to install: {package}")
    
    # Step 2: Create directories
    print("\n📁 Step 2: Creating directories...")
    os.makedirs('./trading_logs', exist_ok=True)
    os.makedirs('./models/marl', exist_ok=True)
    os.makedirs('./models/lstm', exist_ok=True)
    print("   ✅ Directories created")
    
    # Step 3: Get Kotak Neo credentials
    # print("\n🔑 Step 3: Setting up Kotak Neo credentials")
    # print("\nTo get your Kotak Neo API credentials:")
    # print("1. Visit: https://www.kotaksecurities.com/platform/kotak-neo-trade-api/")
    # print("2. Login with your Kotak Neo credentials")
    # print("3. Generate API credentials (consumer key and secret)")
    # print("4. Register for TOTP (Google Authenticator)")
    # print("5. Note down your UCC from profile section\n")
    
    # credentials = {}
    # credentials['consumer_key'] = input("Enter Consumer Key: ").strip()
    # credentials['consumer_secret'] = input("Enter Consumer Secret: ").strip()
    # credentials['mobile_number'] = input("Enter Mobile Number (with country code, e.g., +919876543210): ").strip()
    # credentials['ucc'] = input("Enter UCC (from profile): ").strip()
    # credentials['mpin'] = input("Enter MPIN: ").strip()
    
    # # TOTP setup
    # print("\n🔐 TOTP Setup:")
    # print("After scanning QR code in Google Authenticator, you'll have a secret key")
    # totp_secret = input("Enter TOTP Secret (from Google Authenticator): ").strip()
    # if totp_secret:
    #     credentials['totp_secret'] = totp_secret
    
    # # Save credentials
    # with open('./kotak_credentials.json', 'w') as f:
    #     json.dump(credentials, f, indent=2)
    
    # print("\n✅ Credentials saved to kotak_credentials.json")
    
    # Step 4: Test connection
    credentials = {
        "consumer_key": "e43e2724-c425-43ba-9b6a-f8881570e12f",
        "consumer_secret": "None",
        "mobile_number": "+919737785068",
        "mpin": "050505",
        "totp_secret": "5CWUCE5HFTH5LOC2FSIBMFZHOI",
        "ucc": "X81IC",
        "environment": "uat"
    }
    print("\n🔌 Step 4: Testing connection...")
    try:
        from kotak_neo_connector import KotakNeoConnector
        
        connector = KotakNeoConnector(
            consumer_key=credentials['consumer_key'],
            consumer_secret=credentials['consumer_secret'],
            mobile_number=credentials['mobile_number'],
            mpin=credentials['mpin'],
            totp_secret=credentials.get('totp_secret'),
            ucc=credentials['ucc'],
            environment='uat'  # Test in UAT first
        )
        
        if connector.login():
            print("✅ Connection successful!")
            connector.logout()
        else:
            print("❌ Connection failed. Please check credentials.")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
    
    print("\n" + "="*70)
    print("Setup complete!")
    print("="*70)
    print("\nNext steps:")
    print("1. For paper trading: python run_kotak_trading.py --paper")
    print("2. For live trading (after UAT testing): python run_kotak_trading.py --live")
    print("\nNote: Always test in UAT environment first!")

if __name__ == "__main__":
    main()