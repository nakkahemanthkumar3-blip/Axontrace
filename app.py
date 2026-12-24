import os
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from detector import detect_image
from video_utils import detect_video
from audio_utils import analyze_audio
from database import init_db, save_scan, get_all_scans
from api import api as api_blueprint
from live import live as live_blueprint
from housekeeping import cleanup_static

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

ALLOWED_IMAGES = {'jpg', 'jpeg', 'png', 'webp'}
ALLOWED_VIDEOS = {'mp4', 'avi', 'mov'}
ALLOWED_AUDIO  = {'mp3', 'wav', 'ogg', 'm4a', 'webm'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
for _d in ('frames', 'heatmaps', 'audio'):
    os.makedirs(os.path.join(app.static_folder, _d), exist_ok=True)
init_db()
app.register_blueprint(api_blueprint)
app.register_blueprint(live_blueprint)

@app.before_request
def _housekeeping():
    cleanup_static(app.static_folder)   # throttled: runs at most every few minutes

def allowed_file(filename, allowed):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed

# ── Pages ──────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/image')
def image_page():
    return render_template('image.html')

@app.route('/video')
def video_page():
    return render_template('video.html')

@app.route('/audio')
def audio_page():
    return render_template('audio.html')

@app.route('/live')
def live_page():
    return render_template('live.html')

@app.route('/link')
def link_page():
    return render_template('link.html')

@app.route('/history')
def history():
    scans = get_all_scans()
    return render_template('history.html', scans=scans)

# ── Scan Routes ────────────────────────────────────────────────────
@app.route('/scan/image', methods=['POST'])
def scan_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'})
    file = request.files['file']
    if not allowed_file(file.filename, ALLOWED_IMAGES):
        return jsonify({'error': 'Invalid file type'})
    filename  = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)
    detection = detect_image(save_path)
    if detection['result'] != 'ERROR':
        save_scan(filename, 'image', detection['result'], detection['confidence'])
    try:
        os.remove(save_path)
    except:
        pass
    return jsonify({
        'result':             detection['result'],
        'percent':            detection['percent'],
        'confidence':         detection['confidence'],
        'eye_analysis':       detection.get('eye_analysis', 'N/A'),
        'skin_analysis':      detection.get('skin_analysis', 'N/A'),
        'face_geometry':      detection.get('face_geometry', 'N/A'),
        'frequency':          detection.get('frequency', 'N/A'),
        'model_score':        detection.get('model_score', 'N/A'),
        'biometric_score':    detection.get('biometric_score', 'N/A'),
        'face_used':          detection.get('face_used', 'N/A')
    })

@app.route('/scan/video', methods=['POST'])
def scan_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'})
    file = request.files['file']
    if not allowed_file(file.filename, ALLOWED_VIDEOS):
        return jsonify({'error': 'Invalid file type'})
    filename  = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)
    detection = detect_video(save_path)
    save_scan(filename, 'video', detection['result'], detection['confidence'])
    try:
        os.remove(save_path)
    except:
        pass
    return jsonify({
        'result':       detection['result'],
        'percent':      detection['percent'],
        'confidence':   detection['confidence'],
        'frames':       detection.get('frames', []),
        'frames_fake':  detection.get('frames_fake', 0),
        'frames_total': detection.get('frames_total', 0),
        'audio_path':   detection.get('audio_path', None)
    })

@app.route('/scan/audio', methods=['POST'])
def scan_audio():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'})
    file = request.files['file']
    filename  = secure_filename(file.filename) if file.filename else 'recording.webm'
    if not filename or filename == '':
        filename = 'recording.webm'
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)
    detection = analyze_audio(save_path)
    save_scan(filename, 'audio', detection['result'], detection['confidence'])
    try:
        os.remove(save_path)
    except:
        pass
    return jsonify({
        'result':     detection['result'],
        'percent':    detection['percent'],
        'confidence': detection['confidence'],
        'flatness':   detection.get('flatness', 'N/A'),
        'zcr':        detection.get('zcr', 'N/A'),
        'mfcc':       detection.get('mfcc', 'N/A'),
        'pitch':      detection.get('pitch', 'N/A')
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)