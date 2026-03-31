# trading/dashboard_kotak.py
"""
Web dashboard for Kotak Neo trading
"""

from flask import Flask, render_template, jsonify
import json
from datetime import datetime
import threading
import os

app = Flask(__name__)

# Global state (updated by trading engine)
trading_state = {
    'positions': {},
    'cash': 1000000,
    'pnl': 0,
    'trades': [],
    'last_update': datetime.now().isoformat(),
    'mode': 'PAPER',  # PAPER, UAT, or LIVE
    'environment': 'uat',
    'connection_status': 'disconnected'
}

@app.route('/')
def index():
    """Main dashboard"""
    return render_template('./dashboard_kotak.html')

@app.route('/api/status')
def api_status():
    """Get current trading status"""
    return jsonify(trading_state)

@app.route('/api/positions')
def api_positions():
    """Get current positions"""
    total_value = 0
    for symbol, qty in trading_state['positions'].items():
        # In real implementation, this would fetch current price
        # For now, use simplified calculation
        total_value += qty * 100
    
    return jsonify({
        'positions': trading_state['positions'],
        'total_value': total_value,
        'count': len(trading_state['positions'])
    })

@app.route('/api/trades')
def api_trades():
    """Get recent trades"""
    return jsonify({'trades': trading_state['trades'][-50:]})  # Last 50 trades

@app.route('/api/metrics')
def api_metrics():
    """Get performance metrics"""
    if not trading_state['trades']:
        return jsonify({'win_rate': 0, 'avg_trade': 0, 'largest_win': 0, 'largest_loss': 0})
    
    trades = trading_state['trades']
    
    # Calculate win rate (simplified)
    wins = sum(1 for t in trades if (t.get('pnl', 0) > 0))
    win_rate = (wins / len(trades)) * 100 if trades else 0
    
    # Average trade P&L
    pnls = [t.get('pnl', 0) for t in trades]
    avg_trade = sum(pnls) / len(pnls) if pnls else 0
    
    # Largest win/loss
    largest_win = max(pnls) if pnls else 0
    largest_loss = min(pnls) if pnls else 0
    
    return jsonify({
        'win_rate': round(win_rate, 1),
        'avg_trade': round(avg_trade, 2),
        'largest_win': round(largest_win, 2),
        'largest_loss': round(largest_loss, 2),
        'total_trades': len(trades)
    })

def update_dashboard(state):
    """Update dashboard state (called by trading engine)"""
    global trading_state
    trading_state.update(state)
    trading_state['last_update'] = datetime.now().isoformat()

def run_dashboard(port=5001):
    """Run the dashboard server"""
    print(f"📊 Dashboard starting at http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)