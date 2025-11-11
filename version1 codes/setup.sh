#!/bin/bash

echo "🚀 Setting up Simple Video Analysis System..."

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo "⬇️  Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p logs

echo "✅ Setup complete!"
echo ""
echo "To run the system:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Start the web interface: python app.py"
echo "3. Open browser: http://localhost:5000"
echo ""
echo "📝 Usage:"
echo "- Upload videos through the web interface"
echo "- Monitor processing progress on dashboard"
echo "- Search for faces, vehicles, and license plates"
echo "- View detailed results for each video"
