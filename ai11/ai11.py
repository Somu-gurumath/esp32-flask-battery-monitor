"""
AI-Powered Battery Management System (BMS)
Flask Backend with ML Predictions & Dashboard
FINAL VERSION - Complete with improved API endpoints
"""

from flask import Flask, request, jsonify, render_template_string, make_response
from flask_cors import CORS
from datetime import datetime, timedelta
import sqlite3
import joblib
import numpy as np
import os
import traceback
from io import StringIO
import csv


app = Flask(__name__)
CORS(app)

# ===================== CONFIG =====================
DB_PATH = 'battery_data.db'
MODEL_1 = 'my_dmegc_2600mah_model.joblib'
MODEL_2 = 'trained_battery_model.joblib'

# Battery specifications
BATTERY_CAPACITY_MAH = 2600
NOMINAL_VOLTAGE = 3.7
MAX_VOLTAGE = 4.2
MIN_VOLTAGE = 3.0
CUTOFF_VOLTAGE = 2.8
INTERNAL_RESISTANCE = 0.15  # ohms (adjust for your battery)

# Global variables for Coulomb counting
last_timestamp = None
accumulated_mah = 0  # Total mAh consumed since last full charge

# ===================== DATABASE =====================
def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    c.execute('''CREATE TABLE IF NOT EXISTS battery_readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        temp_c REAL,
        battery_v REAL,
        current_ma REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        soh REAL,
        rul_cycles INTEGER,
        remaining_charge_percent REAL,
        remaining_charge_mah REAL,
        health_status TEXT,
        recommendations TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # Table to track cycle count for proper SOH
    c.execute('''CREATE TABLE IF NOT EXISTS battery_cycles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cycle_count INTEGER DEFAULT 0,
        total_mah_charged REAL DEFAULT 0,
        total_mah_discharged REAL DEFAULT 0,
        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # Initialize cycle counter if not exists
    c.execute('SELECT COUNT(*) FROM battery_cycles')
    if c.fetchone()[0] == 0:
        c.execute('INSERT INTO battery_cycles (cycle_count) VALUES (0)')
    
    conn.commit()
    conn.close()
    print("✅ Database initialized")

# ===================== ML MODEL LOADING =====================
ml_model_1 = None
ml_model_2 = None

def load_models():
    """Load both trained models"""
    global ml_model_1, ml_model_2
    
    try:
        if os.path.exists(MODEL_1):
            ml_model_1 = joblib.load(MODEL_1)
            print(f"✅ Loaded {MODEL_1}")
        else:
            print(f"⚠️ {MODEL_1} not found")
    except Exception as e:
        print(f"❌ Error loading {MODEL_1}: {e}")
    
    try:
        if os.path.exists(MODEL_2):
            ml_model_2 = joblib.load(MODEL_2)
            print(f"✅ Loaded {MODEL_2}")
        else:
            print(f"⚠️ {MODEL_2} not found")
    except Exception as e:
        print(f"❌ Error loading {MODEL_2}: {e}")

# ===================== BATTERY CALCULATIONS =====================

def compensate_voltage_for_load(voltage, current_ma):
    """Compensate voltage reading for load to get true open-circuit voltage"""
    if current_ma > 0:  # Discharging
        voltage_drop = (current_ma / 1000) * INTERNAL_RESISTANCE
        return voltage + voltage_drop
    elif current_ma < 0:  # Charging
        voltage_rise = (abs(current_ma) / 1000) * INTERNAL_RESISTANCE
        return voltage - voltage_rise
    return voltage

def voltage_to_soc(voltage):
    """Convert open-circuit voltage to SOC percentage"""
    if voltage >= 4.15:
        return 100.0
    elif voltage >= 4.05:
        return 90 + ((voltage - 4.05) / 0.10) * 10
    elif voltage >= 3.95:
        return 80 + ((voltage - 3.95) / 0.10) * 10
    elif voltage >= 3.85:
        return 70 + ((voltage - 3.85) / 0.10) * 10
    elif voltage >= 3.75:
        return 60 + ((voltage - 3.75) / 0.10) * 10
    elif voltage >= 3.70:
        return 50 + ((voltage - 3.70) / 0.05) * 10
    elif voltage >= 3.65:
        return 40 + ((voltage - 3.65) / 0.05) * 10
    elif voltage >= 3.55:
        return 30 + ((voltage - 3.55) / 0.10) * 10
    elif voltage >= 3.45:
        return 20 + ((voltage - 3.45) / 0.10) * 10
    elif voltage >= 3.30:
        return 10 + ((voltage - 3.30) / 0.15) * 10
    elif voltage >= 3.00:
        return ((voltage - 3.00) / 0.30) * 10
    else:
        return 0.0

def calculate_remaining_charge(voltage, current_ma, time_delta_seconds):
    """Calculate SOC using Coulomb Counting + Voltage Compensation"""
    global accumulated_mah, last_timestamp
    
    # 1. Coulomb Counting: Track actual mAh consumed
    if time_delta_seconds > 0 and time_delta_seconds < 60:  # Sanity check
        mah_delta = (current_ma * time_delta_seconds) / 3600
        accumulated_mah += mah_delta
        accumulated_mah = max(0, min(BATTERY_CAPACITY_MAH, accumulated_mah))
    
    # 2. Calculate SOC from coulomb counting
    soc_coulomb = ((BATTERY_CAPACITY_MAH - accumulated_mah) / BATTERY_CAPACITY_MAH) * 100
    
    # 3. Compensate voltage for load
    voltage_compensated = compensate_voltage_for_load(voltage, current_ma)
    
    # 4. Get SOC from compensated voltage
    soc_voltage = voltage_to_soc(voltage_compensated)
    
    # 5. Fusion: Blend coulomb counting (70%) + voltage (30%)
    soc_final = (soc_coulomb * 0.7) + (soc_voltage * 0.3)
    
    # 6. Reset accumulated_mah if fully charged
    if voltage > 4.15 and current_ma < 0:  # Charging and high voltage
        accumulated_mah = 0
        soc_final = 100.0
    
    # 7. Update cycle count
    update_cycle_count(current_ma, mah_delta if time_delta_seconds > 0 else 0)
    
    return round(max(0, min(100, soc_final)), 1)

def update_cycle_count(current_ma, mah_delta):
    """Track charge/discharge cycles for proper SOH calculation"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('SELECT cycle_count, total_mah_discharged, total_mah_charged FROM battery_cycles ORDER BY id DESC LIMIT 1')
        row = c.fetchone()
        
        if row:
            cycle_count, total_discharged, total_charged = row
            
            if current_ma > 0:  # Discharging
                total_discharged += abs(mah_delta)
            elif current_ma < 0:  # Charging
                total_charged += abs(mah_delta)
            
            # If we've charged/discharged a full capacity, increment cycle
            if total_discharged >= BATTERY_CAPACITY_MAH:
                cycle_count += 1
                total_discharged = 0
            
            if total_charged >= BATTERY_CAPACITY_MAH:
                total_charged = 0
            
            c.execute('''UPDATE battery_cycles SET 
                        cycle_count = ?, 
                        total_mah_discharged = ?,
                        total_mah_charged = ?,
                        last_updated = CURRENT_TIMESTAMP
                        WHERE id = (SELECT MAX(id) FROM battery_cycles)''',
                     (cycle_count, total_discharged, total_charged))
            conn.commit()
        
        conn.close()
    except Exception as e:
        print(f"Cycle count error: {e}")

def get_cycle_count():
    """Get current cycle count from database"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT cycle_count FROM battery_cycles ORDER BY id DESC LIMIT 1')
        row = c.fetchone()
        conn.close()
        return row[0] if row else 0
    except:
        return 0

def calculate_soh(voltage, current_ma, temp_c):
    """Calculate State of Health based on CYCLE COUNT"""
    cycle_count = get_cycle_count()
    
    # Base SOH from cycle count
    if cycle_count <= 100:
        base_soh = 100.0 - (cycle_count * 0.05)
    elif cycle_count <= 500:
        base_soh = 95.0 - ((cycle_count - 100) * 0.0375)
    elif cycle_count <= 1000:
        base_soh = 80.0 - ((cycle_count - 500) * 0.02)
    else:
        base_soh = 70.0 - ((cycle_count - 1000) * 0.01)
    
    # Temperature stress modifier
    OPTIMAL_TEMP = 25.0
    temp_deviation = abs(temp_c - OPTIMAL_TEMP)
    
    if temp_deviation > 20:
        temp_penalty = (temp_deviation - 20) * 0.2
        base_soh -= temp_penalty
    
    # Voltage stress
    if voltage < 3.0:
        base_soh -= 2
    
    # High current stress
    if abs(current_ma) > 2600:
        base_soh -= 0.5
    
    return round(max(50, min(100, base_soh)), 2)

def calculate_rul(soh, voltage, temp_c):
    """Calculate Remaining Useful Life based on SOH"""
    current_cycles = get_cycle_count()
    
    # Estimate remaining cycles to 80% SOH
    if soh >= 95:
        remaining = 900 - current_cycles
    elif soh >= 90:
        remaining = 700 - current_cycles
    elif soh >= 85:
        remaining = 500 - current_cycles
    elif soh >= 80:
        remaining = 300 - current_cycles
    elif soh >= 70:
        remaining = 200 - current_cycles
    else:
        remaining = 100 - current_cycles
    
    # Temperature adjustment
    if temp_c > 45:
        remaining = int(remaining * 0.6)
    elif temp_c > 35:
        remaining = int(remaining * 0.85)
    elif temp_c < 0:
        remaining = int(remaining * 0.7)
    
    return max(0, remaining)

def predict_with_ml(voltage, current_ma, temp_c):
    """Use ML models for prediction"""
    try:
        features = np.array([[voltage, current_ma, temp_c]])
        
        soh_ml = None
        rul_ml = None
        
        if ml_model_1 is not None:
            try:
                pred = ml_model_1.predict(features)
                if len(pred) >= 2:
                    soh_ml = float(pred[0])
                    rul_ml = int(pred[1])
                else:
                    soh_ml = float(pred[0])
            except:
                pass
        
        if (soh_ml is None) and (ml_model_2 is not None):
            try:
                pred = ml_model_2.predict(features)
                if len(pred) >= 2:
                    soh_ml = float(pred[0])
                    rul_ml = int(pred[1])
                else:
                    soh_ml = float(pred[0])
            except:
                pass
        
        return soh_ml, rul_ml
    
    except Exception as e:
        print(f"ML Prediction Error: {e}")
        return None, None

def get_health_status(soh):
    """Get battery health status"""
    if soh >= 90:
        return "Excellent"
    elif soh >= 80:
        return "Good"
    elif soh >= 70:
        return "Fair"
    elif soh >= 50:
        return "Poor"
    else:
        return "Critical"

def get_recommendations(soh, voltage, current_ma, temp_c, charge_percent):
    """Generate smart recommendations"""
    recs = []
    
    if charge_percent < 15:
        recs.append("🔋 Critical battery level! Charge immediately to prevent damage.")
    elif charge_percent < 25:
        recs.append("⚡ Low battery. Charge soon to maintain battery health.")
    elif charge_percent > 95:
        recs.append("🔌 Battery nearly full. Disconnect charger to prevent overcharge.")
    
    if temp_c > 45:
        recs.append("🔥 High temperature! Reduce load or improve cooling immediately.")
    elif temp_c > 40:
        recs.append("⚠️ Temperature elevated. Monitor closely and reduce load if possible.")
    elif temp_c < 0:
        recs.append("❄️ Temperature too low! Warm battery before heavy use.")
    elif temp_c < 10:
        recs.append("🌡️ Low temperature. Battery performance may be reduced.")
    
    if voltage < 3.0:
        recs.append("🚨 Critical voltage! Charge immediately to prevent permanent damage.")
    elif voltage < 3.2:
        recs.append("⚠️ Low voltage. Charge battery soon.")
    elif voltage > 4.25:
        recs.append("⚡ Voltage too high! Disconnect charger immediately.")
    
    if abs(current_ma) > 2600:
        recs.append("⚡ Current exceeds 1C rate. High stress on battery!")
    elif abs(current_ma) > 2000:
        recs.append("🔌 High current draw. Reduce load for longer battery life.")
    
    if soh < 50:
        recs.append("🔴 Battery health critical. Replacement strongly recommended.")
    elif soh < 70:
        recs.append("🟡 Battery showing degradation. Avoid deep discharges.")
    elif soh < 85:
        recs.append("🟢 Battery health good. Normal usage patterns recommended.")
    
    if 20 <= temp_c <= 30 and 3.5 <= voltage <= 4.1 and abs(current_ma) < 1300 and soh >= 85:
        recs.append("✅ All parameters optimal! Battery in excellent condition.")
    
    if not recs:
        recs.append("✅ All systems normal. Continue regular operation.")
    
    return " | ".join(recs)

# ===================== API ROUTES =====================

@app.route('/status', methods=['GET'])
def status():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': {
            'model_1': ml_model_1 is not None,
            'model_2': ml_model_2 is not None
        },
        'cycle_count': get_cycle_count()
    })

@app.route('/api/battery-data', methods=['POST'])
def receive_battery_data():
    """Receive data from ESP32"""
    global last_timestamp
    
    try:
        data = request.get_json()
        
        temp_c = data.get('temp_c')
        battery_v = data.get('battery_v')
        current_ma = data.get('current_ma')
        
        if temp_c is None or battery_v is None or current_ma is None:
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Calculate time delta
        current_time = datetime.now()
        if last_timestamp is None:
            time_delta = 3.0
        else:
            time_delta = (current_time - last_timestamp).total_seconds()
        last_timestamp = current_time
        
        # Store in database
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO battery_readings (temp_c, battery_v, current_ma)
                     VALUES (?, ?, ?)''', (temp_c, battery_v, current_ma))
        conn.commit()
        reading_id = c.lastrowid
        conn.close()
        
        # Calculate remaining charge
        charge_percent = calculate_remaining_charge(battery_v, current_ma, time_delta)
        charge_mah = (charge_percent / 100.0) * BATTERY_CAPACITY_MAH
        
        # ML Prediction
        soh_ml, rul_ml = predict_with_ml(battery_v, current_ma, temp_c)
        
        if soh_ml is None:
            soh = calculate_soh(battery_v, current_ma, temp_c)
        else:
            soh = max(0, min(100, soh_ml))
        
        if rul_ml is None:
            rul = calculate_rul(soh, battery_v, temp_c)
        else:
            rul = max(0, rul_ml)
        
        health_status = get_health_status(soh)
        recommendations = get_recommendations(soh, battery_v, current_ma, temp_c, charge_percent)
        
        # Store prediction
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO predictions (soh, rul_cycles, remaining_charge_percent, 
                     remaining_charge_mah, health_status, recommendations)
                     VALUES (?, ?, ?, ?, ?, ?)''', 
                  (soh, rul, charge_percent, charge_mah, health_status, recommendations))
        conn.commit()
        conn.close()
        
        return jsonify({
            'success': True,
            'reading_id': reading_id,
            'prediction': {
                'soh': soh,
                'rul_cycles': rul,
                'remaining_charge_percent': round(charge_percent, 1),
                'remaining_charge_mah': round(charge_mah, 0),
                'health_status': health_status,
                'recommendations': recommendations,
                'ml_used': soh_ml is not None,
                'cycle_count': get_cycle_count()
            }
        }), 200
    
    except Exception as e:
        print(f"Error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/latest', methods=['GET'])
def get_latest():
    """Get latest battery reading + prediction"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('''SELECT temp_c, battery_v, current_ma, created_at 
                     FROM battery_readings ORDER BY id DESC LIMIT 1''')
        reading = c.fetchone()
        
        c.execute('''SELECT soh, rul_cycles, remaining_charge_percent, remaining_charge_mah,
                     health_status, recommendations, created_at
                     FROM predictions ORDER BY id DESC LIMIT 1''')
        prediction = c.fetchone()
        
        conn.close()
        
        if reading and prediction:
            return jsonify({
                'reading': {
                    'temp_c': reading[0],
                    'battery_v': reading[1],
                    'current_ma': reading[2],
                    'timestamp': reading[3]
                },
                'prediction': {
                    'soh': prediction[0],
                    'rul_cycles': prediction[1],
                    'remaining_charge_percent': prediction[2],
                    'remaining_charge_mah': prediction[3],
                    'health_status': prediction[4],
                    'recommendations': prediction[5],
                    'timestamp': prediction[6]
                }
            })
        else:
            return jsonify({'error': 'No data available'}), 404
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """
    Get historical data with flexible parameters
    
    Query Parameters:
    - limit: Number of records (default: 50, max: 10000)
    - hours: Get last N hours of data
    - days: Get last N days of data
    - start_date: Start date (YYYY-MM-DD HH:MM:SS)
    - end_date: End date (YYYY-MM-DD HH:MM:SS)
    """
    try:
        # Get query parameters
        limit = request.args.get('limit', default=50, type=int)
        hours = request.args.get('hours', type=int)
        days = request.args.get('days', type=int)
        start_date = request.args.get('start_date', type=str)
        end_date = request.args.get('end_date', type=str)
        
        # Cap maximum limit
        limit = min(limit, 10000)
        
        conn = sqlite3.connect(DB_PATH)
        
        # Build query based on parameters
        base_query = '''
            SELECT r.temp_c, r.battery_v, r.current_ma, r.created_at,
                   p.soh, p.rul_cycles, p.remaining_charge_percent, p.health_status
            FROM battery_readings r
            LEFT JOIN predictions p ON r.id = p.id
        '''
        
        where_clauses = []
        params = []
        
        # Time-based filters
        if hours:
            where_clauses.append("r.created_at >= datetime('now', ?)")
            params.append(f'-{hours} hours')
        elif days:
            where_clauses.append("r.created_at >= datetime('now', ?)")
            params.append(f'-{days} days')
        elif start_date and end_date:
            where_clauses.append("r.created_at BETWEEN ? AND ?")
            params.extend([start_date, end_date])
        elif start_date:
            where_clauses.append("r.created_at >= ?")
            params.append(start_date)
        elif end_date:
            where_clauses.append("r.created_at <= ?")
            params.append(end_date)
        
        # Complete query
        if where_clauses:
            query = base_query + ' WHERE ' + ' AND '.join(where_clauses)
        else:
            query = base_query
        
        query += f' ORDER BY r.id DESC LIMIT {limit}'
        
        c = conn.cursor()
        c.execute(query, params)
        rows = c.fetchall()
        conn.close()
        
        history = []
        for row in rows:
            history.append({
                'temp_c': row[0],
                'voltage': row[1],
                'current_ma': row[2],
                'timestamp': row[3],
                'soh': row[4],
                'rul': row[5],
                'charge_percent': row[6],
                'status': row[7]
            })
        
        return jsonify({
            'history': history[::-1],  # Reverse to oldest-first
            'count': len(history),
            'limit': limit
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history/all', methods=['GET'])
def get_all_history():
    """
    Get ALL historical data with pagination
    
    Query Parameters:
    - page: Page number (default: 1)
    - per_page: Records per page (default: 1000, max: 5000)
    """
    try:
        page = request.args.get('page', default=1, type=int)
        per_page = request.args.get('per_page', default=1000, type=int)
        
        # Cap per_page
        per_page = min(per_page, 5000)
        offset = (page - 1) * per_page
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Get total count
        c.execute('SELECT COUNT(*) FROM battery_readings')
        total_records = c.fetchone()[0]
        
        # Get paginated data
        c.execute('''
            SELECT r.temp_c, r.battery_v, r.current_ma, r.created_at,
                   p.soh, p.rul_cycles, p.remaining_charge_percent, p.health_status
            FROM battery_readings r
            LEFT JOIN predictions p ON r.id = p.id
            ORDER BY r.id ASC
            LIMIT ? OFFSET ?
        ''', (per_page, offset))
        
        rows = c.fetchall()
        conn.close()
        
        history = []
        for row in rows:
            history.append({
                'temp_c': row[0],
                'voltage': row[1],
                'current_ma': row[2],
                'timestamp': row[3],
                'soh': row[4],
                'rul': row[5],
                'charge_percent': row[6],
                'status': row[7]
            })
        
        total_pages = (total_records + per_page - 1) // per_page
        
        return jsonify({
            'history': history,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total_records': total_records,
                'total_pages': total_pages,
                'has_next': page < total_pages,
                'has_prev': page > 1
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/export/csv', methods=['GET'])
def export_csv():
    """Export all data as CSV file"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('''
            SELECT r.id, r.temp_c, r.battery_v, r.current_ma, r.created_at,
                   p.soh, p.rul_cycles, p.remaining_charge_percent, 
                   p.remaining_charge_mah, p.health_status
            FROM battery_readings r
            LEFT JOIN predictions p ON r.id = p.id
            ORDER BY r.id ASC
        ''')
        
        rows = c.fetchall()
        conn.close()
        
        # Create CSV
        si = StringIO()
        writer = csv.writer(si)
        
        # Write header
        writer.writerow([
            'ID', 'Temperature(°C)', 'Voltage(V)', 'Current(mA)', 'Timestamp',
            'SOH(%)', 'RUL(cycles)', 'Charge(%)', 'Charge(mAh)', 'Health Status'
        ])
        
        # Write data
        for row in rows:
            writer.writerow(row)
        
        # Create response
        output = make_response(si.getvalue())
        output.headers["Content-Disposition"] = f"attachment; filename=battery_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output.headers["Content-type"] = "text/csv"
        
        return output
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get database statistics"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Total records
        c.execute('SELECT COUNT(*) FROM battery_readings')
        total_readings = c.fetchone()[0]
        
        # Date range
        c.execute('SELECT MIN(created_at), MAX(created_at) FROM battery_readings')
        date_range = c.fetchone()
        
        # Averages
        c.execute('''
            SELECT 
                AVG(temp_c), MIN(temp_c), MAX(temp_c),
                AVG(battery_v), MIN(battery_v), MAX(battery_v),
                AVG(current_ma), MIN(current_ma), MAX(current_ma)
            FROM battery_readings
        ''')
        stats = c.fetchone()
        
        # Latest SOH
        c.execute('SELECT soh, health_status FROM predictions ORDER BY id DESC LIMIT 1')
        latest_health = c.fetchone()
        
        conn.close()
        
        return jsonify({
            'total_readings': total_readings,
            'date_range': {
                'oldest': date_range[0],
                'newest': date_range[1]
            },
            'temperature': {
                'avg': round(stats[0], 2) if stats[0] else None,
                'min': stats[1],
                'max': stats[2]
            },
            'voltage': {
                'avg': round(stats[3], 3) if stats[3] else None,
                'min': stats[4],
                'max': stats[5]
            },
            'current': {
                'avg': round(stats[6], 1) if stats[6] else None,
                'min': stats[7],
                'max': stats[8]
            },
            'health': {
                'current_soh': latest_health[0] if latest_health else None,
                'status': latest_health[1] if latest_health else None
            },
            'cycle_count': get_cycle_count()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ===================== DASHBOARD =====================

@app.route('/')
def dashboard():
    """Main dashboard"""
    return render_template_string(DASHBOARD_HTML)

DASHBOARD_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>AI Battery BMS Dashboard</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #fff;
            padding: 20px;
            min-height: 100vh;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        
        header {
            text-align: center;
            padding: 30px 0;
            margin-bottom: 30px;
            border-bottom: 2px solid rgba(255,255,255,0.3);
        }
        h1 { font-size: 2.5em; margin-bottom: 10px; }
        .subtitle { opacity: 0.9; font-size: 1.1em; }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .card {
            background: rgba(255,255,255,0.15);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .card h2 {
            font-size: 0.9em;
            text-transform: uppercase;
            opacity: 0.8;
            margin-bottom: 15px;
            letter-spacing: 1px;
        }
        
        .value {
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }
        
        .unit {
            font-size: 0.5em;
            opacity: 0.8;
            margin-left: 5px;
        }
        
        .status {
            display: inline-block;
            padding: 8px 20px;
            border-radius: 20px;
            font-weight: bold;
            margin-top: 10px;
        }
        
        .status.excellent { background: #10b981; }
        .status.good { background: #3b82f6; }
        .status.fair { background: #f59e0b; }
        .status.poor { background: #ef4444; }
        .status.critical { background: #dc2626; }
        
        .charge-bar {
            width: 100%;
            height: 30px;
            background: rgba(255,255,255,0.2);
            border-radius: 15px;
            margin-top: 15px;
            overflow: hidden;
            position: relative;
        }
        
        .charge-fill {
            height: 100%;
            background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            font-size: 0.9em;
        }
        
        .charge-fill.low { background: linear-gradient(90deg, #ef4444 0%, #f87171 100%); }
        .charge-fill.medium { background: linear-gradient(90deg, #f59e0b 0%, #fbbf24 100%); }
        
        .recommendations {
            background: rgba(255,255,255,0.2);
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
            font-size: 0.95em;
            line-height: 1.6;
        }
        
        .timestamp {
            opacity: 0.7;
            font-size: 0.85em;
            margin-top: 10px;
        }
        
        #status-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: #10b981;
            margin-right: 8px;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        
        .sub-value {
            font-size: 0.5em;
            opacity: 0.8;
            display: block;
            margin-top: 5px;
        }
        
        @media (max-width: 768px) {
            .grid { grid-template-columns: 1fr; }
            h1 { font-size: 2em; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🔋 AI Battery BMS</h1>
            <p class="subtitle">
                <span id="status-indicator"></span>
                Predictive Maintenance Dashboard
            </p>
        </header>
        
        <div class="grid">
            <div class="card">
                <h2>🔋 Battery Charge</h2>
                <div class="value" id="charge-percent">--<span class="unit">%</span></div>
                <div class="charge-bar">
                    <div class="charge-fill" id="charge-bar" style="width: 0%;">0%</div>
                </div>
                <div class="sub-value" id="charge-mah">-- mAh remaining</div>
            </div>
            
            <div class="card">
                <h2>⚡ Voltage</h2>
                <div class="value" id="voltage">--<span class="unit">V</span></div>
                <div class="timestamp" id="voltage-time">Waiting for data...</div>
            </div>
            
            <div class="card">
                <h2>🔌 Current</h2>
                <div class="value" id="current">--<span class="unit">mA</span></div>
                <div class="timestamp" id="current-time"></div>
            </div>
            
            <div class="card">
                <h2>🌡️ Temperature</h2>
                <div class="value" id="temp">--<span class="unit">°C</span></div>
                <div class="timestamp" id="temp-time"></div>
            </div>
            
            <div class="card">
                <h2>💚 State of Health</h2>
                <div class="value" id="soh">--<span class="unit">%</span></div>
                <div class="status" id="health-status">Unknown</div>
            </div>
            
            <div class="card">
                <h2>♻️ Remaining Cycles</h2>
                <div class="value" id="rul">--<span class="unit">cycles</span></div>
                <div class="timestamp">Estimated useful life</div>
            </div>
        </div>
        
        <div class="card">
            <h2>🤖 AI Recommendations</h2>
            <div class="recommendations" id="recommendations">
                Waiting for predictions...
            </div>
        </div>
    </div>
    
    <script>
        async function fetchData() {
            try {
                const res = await fetch('/api/latest');
                const data = await res.json();
                
                if (data.reading && data.prediction) {
                    document.getElementById('temp').innerHTML = 
                        data.reading.temp_c.toFixed(1) + '<span class="unit">°C</span>';
                    document.getElementById('voltage').innerHTML = 
                        data.reading.battery_v.toFixed(3) + '<span class="unit">V</span>';
                    document.getElementById('current').innerHTML = 
                        data.reading.current_ma.toFixed(1) + '<span class="unit">mA</span>';
                    
                    const chargePercent = data.prediction.remaining_charge_percent;
                    const chargeMah = data.prediction.remaining_charge_mah;
                    document.getElementById('charge-percent').innerHTML = 
                        chargePercent.toFixed(1) + '<span class="unit">%</span>';
                    document.getElementById('charge-mah').textContent = 
                        chargeMah.toFixed(0) + ' mAh remaining';
                    
                    const chargeBar = document.getElementById('charge-bar');
                    chargeBar.style.width = chargePercent + '%';
                    chargeBar.textContent = chargePercent.toFixed(0) + '%';
                    
                    chargeBar.className = 'charge-fill';
                    if (chargePercent < 20) {
                        chargeBar.classList.add('low');
                    } else if (chargePercent < 50) {
                        chargeBar.classList.add('medium');
                    }
                    
                    document.getElementById('soh').innerHTML = 
                        data.prediction.soh.toFixed(1) + '<span class="unit">%</span>';
                    document.getElementById('rul').innerHTML = 
                        data.prediction.rul_cycles + '<span class="unit">cycles</span>';
                    
                    const statusEl = document.getElementById('health-status');
                    statusEl.textContent = data.prediction.health_status;
                    statusEl.className = 'status ' + data.prediction.health_status.toLowerCase();
                    
                    document.getElementById('recommendations').textContent = 
                        data.prediction.recommendations;
                    
                    const time = new Date(data.reading.timestamp).toLocaleTimeString();
                    document.querySelectorAll('.timestamp').forEach(el => {
                        if (el.id.includes('time')) el.textContent = 'Updated: ' + time;
                    });
                }
            } catch (err) {
                console.error('Fetch error:', err);
            }
        }
        
        fetchData();
        setInterval(fetchData, 3000);
    </script>
</body>
</html>
'''

# ===================== MAIN =====================

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🔋 AI Battery BMS Starting...")
    print("="*50 + "\n")
    
    init_db()
    load_models()
    
    print("\n" + "="*50)
    print("🚀 Server Starting...")
    print("="*50)
    print("📊 Dashboard: http://0.0.0.0:5000")
    print("📡 API Endpoints:")
    print("   POST /api/battery-data - Receive ESP32 data")
    print("   GET  /api/latest - Get latest reading")
    print("   GET  /api/history?limit=N - Get N readings")
    print("   GET  /api/history?hours=N - Get last N hours")
    print("   GET  /api/history?days=N - Get last N days")
    print("   GET  /api/history/all?page=N - Get all data (paginated)")
    print("   GET  /api/export/csv - Export all data as CSV")
    print("   GET  /api/stats - Get database statistics")
    print("   GET  /status - Health check")
    print("="*50 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)