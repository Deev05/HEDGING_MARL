# MARL Hedging System - Kotak Neo Integration

## Setup Instructions

### 1. Get Kotak Neo API Credentials
1. Visit: https://www.kotaksecurities.com/platform/kotak-neo-trade-api/
2. Login with your Kotak Neo credentials
3. Navigate to API section and generate Consumer Key & Secret
4. Enable TOTP (Google Authenticator) and save the secret
5. Note your UCC from profile section

### 2. Configure Credentials
Edit `./config/kotak_credentials.json` with your details:
```json
{
    "consumer_key": "your_key_here",
    "consumer_secret": "your_secret_here",
    "mobile_number": "+919876543210",
    "mpin": "your_mpin",
    "totp_secret": "your_totp_secret",
    "ucc": "your_ucc",
    "environment": "uat"  # Use 'uat' for testing, 'prod' for live
}
```

### 3. Test Connection
```bash
python test_kotak_neo.py
```

### 4. Run Paper Trading
```bash
python run_kotak_trading.py --paper --dashboard
```

### 5. Run in UAT (with real data, virtual money)
```bash
python run_kotak_trading.py --uat --dashboard
```

### 6. Run Live (REAL MONEY - Be Careful!)
```bash
python run_kotak_trading.py --live --dashboard
```

## Directory Structure
- `trading_logs/` - Trade history and logs
- `models/` - Trained MARL and LSTM models
- `templates/` - Dashboard HTML templates
- `config/` - Configuration files
- `data/` - Market data storage

## Dashboard Access
Once running, open: http://localhost:5000

## Important Notes
- Always test in UAT first!
- Paper trading uses simulated prices
- Live trading requires thorough testing
- Keep your credentials secure
- Never commit credentials to git
