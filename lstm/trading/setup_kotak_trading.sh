#!/bin/bash
# setup_kotak_trading.sh

echo "========================================="
echo "Kotak Neo Trading Environment Setup"
echo "========================================="
echo ""

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | grep -Po '(?<=Python )\d+\.\d+')
if (( $(echo "$python_version < 3.7" | bc -l) )); then
    echo "❌ Python 3.7+ required. Found: $python_version"
    exit 1
else
    echo "✅ Python $python_version found"
fi

# Install required packages
echo ""
echo "📦 Installing required packages..."
pip install --upgrade pip

# Kotak Neo SDK (official)
echo "   Installing Kotak Neo SDK..."
pip install git+https://github.com/Kotak-Neo/Kotak-neo-api-v2.git@v2.0.1#egg=neo_api_client

# Other packages
packages=(
    "pyotp"
    "flask"
    "pandas"
    "numpy"
    "torch"
    "scipy"
    "scikit-learn"
    "matplotlib"
    "seaborn"
    "tqdm"
    "requests"
    "python-dotenv"
)

for package in "${packages[@]}"; do
    echo "   Installing $package..."
    pip install $package
done

echo "✅ All packages installed"

# Create directory structure
echo ""
echo "📁 Creating directory structure..."
mkdir -p ./trading_logs
mkdir -p ./models/marl
mkdir -p ./models/lstm
mkdir -p ./templates
mkdir -p ./config
mkdir -p ./data/historical
mkdir -p ./data/processed

echo "✅ Directories created:"
echo "   • ./trading_logs      - Trade logs"
echo "   • ./models/marl        - MARL checkpoints"
echo "   • ./models/lstm        - LSTM checkpoints"
echo "   • ./templates          - Dashboard templates"
echo "   • ./config             - Configuration files"
echo "   • ./data/historical    - Historical market data"
echo "   • ./data/processed     - Processed features"

# Create credentials template
echo ""
echo "🔐 Creating credentials template..."
cat > ./config/kotak_credentials.json << EOF
{
    "consumer_key": "YOUR_CONSUMER_KEY",
    "consumer_secret": "YOUR_CONSUMER_SECRET",
    "mobile_number": "+919876543210",
    "mpin": "YOUR_MPIN",
    "totp_secret": "YOUR_TOTP_SECRET",
    "ucc": "YOUR_UCC",
    "environment": "uat"
}
EOF
echo "✅ Credentials template created at ./config/kotak_credentials.json"

# Create .env template
echo ""
echo "🔧 Creating environment template..."
cat > .env << EOF
# Kotak Neo Configuration
KOTAK_CONSUMER_KEY=your_consumer_key
KOTAK_CONSUMER_SECRET=your_consumer_secret
KOTAK_MOBILE=+919876543210
KOTAK_MPIN=your_mpin
KOTAK_TOTP_SECRET=your_totp_secret
KOTAK_UCC=your_ucc

# Trading Parameters
DECISION_INTERVAL=15
INITIAL_CAPITAL=1000000
MAX_POSITION_SIZE=100

# Model Paths
MARL_MODEL_PATH=./models/marl
LSTM_MODEL_PATH=./models/lstm
EOF
echo "✅ .env file created"

# Create README
echo ""
echo "📝 Creating README..."
cat > ./README_KOTAK.md << EOF
# MARL Hedging System - Kotak Neo Integration

## Setup Instructions

### 1. Get Kotak Neo API Credentials
1. Visit: https://www.kotaksecurities.com/platform/kotak-neo-trade-api/
2. Login with your Kotak Neo credentials
3. Navigate to API section and generate Consumer Key & Secret
4. Enable TOTP (Google Authenticator) and save the secret
5. Note your UCC from profile section

### 2. Configure Credentials
Edit \`./config/kotak_credentials.json\` with your details:
\`\`\`json
{
    "consumer_key": "your_key_here",
    "consumer_secret": "your_secret_here",
    "mobile_number": "+919876543210",
    "mpin": "your_mpin",
    "totp_secret": "your_totp_secret",
    "ucc": "your_ucc",
    "environment": "uat"  # Use 'uat' for testing, 'prod' for live
}
\`\`\`

### 3. Test Connection
\`\`\`bash
python test_kotak_neo.py
\`\`\`

### 4. Run Paper Trading
\`\`\`bash
python run_kotak_trading.py --paper --dashboard
\`\`\`

### 5. Run in UAT (with real data, virtual money)
\`\`\`bash
python run_kotak_trading.py --uat --dashboard
\`\`\`

### 6. Run Live (REAL MONEY - Be Careful!)
\`\`\`bash
python run_kotak_trading.py --live --dashboard
\`\`\`

## Directory Structure
- \`trading_logs/\` - Trade history and logs
- \`models/\` - Trained MARL and LSTM models
- \`templates/\` - Dashboard HTML templates
- \`config/\` - Configuration files
- \`data/\` - Market data storage

## Dashboard Access
Once running, open: http://localhost:5000

## Important Notes
- Always test in UAT first!
- Paper trading uses simulated prices
- Live trading requires thorough testing
- Keep your credentials secure
- Never commit credentials to git
EOF
echo "✅ README created"

# Create requirements file
echo ""
echo "📋 Creating requirements.txt..."
cat > requirements_kotak.txt << EOF
# Core
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0

# ML/DL
torch>=1.9.0
scikit-learn>=0.24.0

# Kotak Neo
git+https://github.com/Kotak-Neo/Kotak-neo-api-v2.git@v2.0.1#egg=neo_api_client

# Utils
pyotp>=2.6.0
python-dotenv>=0.19.0

# Dashboard
flask>=2.0.0

# Visualization
matplotlib>=3.4.0
seaborn>=0.11.0

# Progress bars
tqdm>=4.62.0

# Data fetching
requests>=2.26.0
EOF
echo "✅ requirements_kotak.txt created"

# Create gitignore
echo ""
echo "🛡️ Creating .gitignore..."
cat > .gitignore << EOF
# Credentials
config/*.json
.env
*.key
*.pem

# Data
*.log
*.csv
*.parquet
*.h5
data/*

# Models
*.pt
*.pth
*.h5
models/*

# Trading logs
trading_logs/*

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
env.bak/
venv.bak/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db
EOF
echo "✅ .gitignore created"

# Final message
echo ""
echo "========================================="
echo "✅ Setup Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Update credentials in ./config/kotak_credentials.json"
echo "2. Run test: python test_kotak_neo.py"
echo "3. Start paper trading: python run_kotak_trading.py --paper --dashboard"
echo "4. Open browser: http://localhost:5000"
echo ""
echo "For more details, see README_KOTAK.md"
echo ""