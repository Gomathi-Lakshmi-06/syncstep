"""
AI Dance Tutor - Main Flask Application
========================================
This is the entry point for the AI Dance Tutor web application.
It handles routing, video uploads, pose processing, and result display.
"""

import os
import sys
import json
import uuid
import atexit
import shutil
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from pose_extractor import extract_pose_data, generate_skeleton_video
from angle_calculator import calculate_joint_angles
from comparator import compare_poses, generate_feedback

app = Flask(__name__)
app.secret_key = 'ai-dance-tutor-secret-key-2024'

# ─── TEMP FILE MANAGEMENT ─────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_ROOT = os.path.join(BASE_DIR, 'temp')

# All runtime files live under temp/
UPLOAD_FOLDER = os.path.join(TEMP_ROOT, 'uploads')
PROCESSED_FOLDER = os.path.join(TEMP_ROOT, 'processed')
VIDEO_FOLDER = os.path.join(TEMP_ROOT, 'videos')
DATA_FOLDER = os.path.join(TEMP_ROOT, 'data')
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}


def cleanup_temp():
    """Delete the entire temp directory tree (if it exists) and recreate empty sub-dirs."""
    try:
        if os.path.exists(TEMP_ROOT):
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)
            print("Cleaned up temp directory.")
    except Exception as e:
        print(f"Cleanup warning: {e}", file=sys.stderr)
    # Always recreate the directory structure
    for folder in [UPLOAD_FOLDER, PROCESSED_FOLDER, VIDEO_FOLDER, DATA_FOLDER]:
        os.makedirs(folder, exist_ok=True)


# Startup cleanup — wipe leftover files from a previous run
cleanup_temp()

# Exit cleanup — wipe temp files when the application stops
atexit.register(cleanup_temp)

# Flask config
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
app.config['VIDEO_FOLDER'] = VIDEO_FOLDER
app.config['DATA_FOLDER'] = DATA_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB max upload


def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    """Home page with overview and navigation."""
    return render_template('index.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Handle video upload for both reference and user dance videos."""
    if request.method == 'POST':
        # Validate that both files are present
        if 'reference_video' not in request.files or 'user_video' not in request.files:
            flash('Please upload both a reference video and your dance video.', 'error')
            return redirect(request.url)

        ref_video = request.files['reference_video']
        user_video = request.files['user_video']

        if ref_video.filename == '' or user_video.filename == '':
            flash('Please select both video files.', 'error')
            return redirect(request.url)

        if not allowed_file(ref_video.filename) or not allowed_file(user_video.filename):
            flash('Invalid file format. Allowed: mp4, avi, mov, mkv', 'error')
            return redirect(request.url)

        # Generate unique session ID for this comparison
        session_id = str(uuid.uuid4())[:8]

        # Save reference video
        ref_filename = f"{session_id}_reference_{secure_filename(ref_video.filename)}"
        ref_path = os.path.join(app.config['UPLOAD_FOLDER'], ref_filename)
        ref_video.save(ref_path)

        # Save user video
        user_filename = f"{session_id}_user_{secure_filename(user_video.filename)}"
        user_path = os.path.join(app.config['UPLOAD_FOLDER'], user_filename)
        user_video.save(user_path)

        flash('Videos uploaded successfully! Click "Analyze" to start processing.', 'success')
        return redirect(url_for('process', session_id=session_id,
                                ref_file=ref_filename, user_file=user_filename))

    return render_template('upload.html')


@app.route('/process')
def process():
    """Show the processing page with session info."""
    session_id = request.args.get('session_id')
    ref_file = request.args.get('ref_file')
    user_file = request.args.get('user_file')

    if not session_id or not ref_file or not user_file:
        flash('Missing processing parameters. Please upload videos again.', 'error')
        return redirect(url_for('upload'))

    return render_template('process.html',
                           session_id=session_id,
                           ref_file=ref_file,
                           user_file=user_file)


@app.route('/api/process', methods=['POST'])
def api_process():
    """
    API endpoint to run pose extraction and comparison.
    Called via AJAX from the processing page.
    """
    data = request.get_json()
    session_id = data.get('session_id')
    ref_file = data.get('ref_file')
    user_file = data.get('user_file')

    ref_path = os.path.join(app.config['UPLOAD_FOLDER'], ref_file)
    user_path = os.path.join(app.config['UPLOAD_FOLDER'], user_file)

    # Validate files exist
    if not os.path.exists(ref_path) or not os.path.exists(user_path):
        return jsonify({'error': 'Video files not found. Please re-upload.'}), 404

    try:
        # ── Step 1: Extract pose data from reference video ──
        print(f"DEBUG: Extracting pose from reference video: {ref_path}")
        ref_pose_data, ref_frame_count = extract_pose_data(ref_path)
        print(f"DEBUG: Reference video frames: {ref_frame_count}, pose frames: {len(ref_pose_data)}")
        if not ref_pose_data:
            return jsonify({'error': 'No human pose detected in reference video. '
                                     'Ensure a person is clearly visible.'}), 400

        # ── Step 2: Extract pose data from user video ──
        print(f"DEBUG: Extracting pose from user video: {user_path}")
        user_pose_data, user_frame_count = extract_pose_data(user_path)
        print(f"DEBUG: User video frames: {user_frame_count}, pose frames: {len(user_pose_data)}")
        if not user_pose_data:
            return jsonify({'error': 'No human pose detected in your dance video. '
                                     'Ensure you are clearly visible.'}), 400

        # ── Step 3: Save pose data as JSON ──
        ref_json_path = os.path.join(app.config['DATA_FOLDER'], f'{session_id}_reference_pose.json')
        user_json_path = os.path.join(app.config['DATA_FOLDER'], f'{session_id}_user_pose.json')

        with open(ref_json_path, 'w') as f:
            json.dump(ref_pose_data, f, indent=2)
        with open(user_json_path, 'w') as f:
            json.dump(user_pose_data, f, indent=2)

        # ── Step 4: Calculate joint angles ──
        ref_angles = calculate_joint_angles(ref_pose_data)
        user_angles = calculate_joint_angles(user_pose_data)

        # ── Step 5: Compare poses and generate scores ──
        comparison_result = compare_poses(ref_angles, user_angles)
        feedback = generate_feedback(comparison_result)

        # ── Step 6: Generate skeleton overlay videos (FAST - no re-detection) ──
        print(f"DEBUG: Starting skeleton video generation for session {session_id}")
        ref_skeleton_filename = f'{session_id}_reference_skeleton.webm'
        user_skeleton_filename = f'{session_id}_user_skeleton.webm'
        ref_skeleton_path = os.path.join(app.config['VIDEO_FOLDER'], ref_skeleton_filename)
        user_skeleton_path = os.path.join(app.config['VIDEO_FOLDER'], user_skeleton_filename)

        print(f"DEBUG: Reference video: {ref_path}")
        print(f"DEBUG: User video: {user_path}")
        print(f"DEBUG: Reference pose frames: {len(ref_pose_data)}")
        print(f"DEBUG: User pose frames: {len(user_pose_data)}")

        # Pass cached pose_data_list to skip expensive re-detection
        print("DEBUG: Generating reference skeleton video...")
        generate_skeleton_video(ref_path, ref_skeleton_path, pose_data_list=ref_pose_data)
        print("DEBUG: Generating user skeleton video...")
        # Pass reference angles so user skeleton highlights correct/error joints.
        generate_skeleton_video(user_path, user_skeleton_path, 
                               pose_data_list=user_pose_data,
                               ref_angles_list=ref_angles)

        print(f"DEBUG: Reference skeleton exists: {os.path.exists(ref_skeleton_path)}")
        print(f"DEBUG: User skeleton exists: {os.path.exists(user_skeleton_path)}")

        # Build full accessible URLs for skeleton videos
        base_url = request.host_url.rstrip('/')
        ref_video_url = f'{base_url}/videos/{ref_skeleton_filename}'
        user_video_url = f'{base_url}/videos/{user_skeleton_filename}'

        # ── Step 7: Save complete results ──
        result = {
            'session_id': session_id,
            'ref_frames': ref_frame_count,
            'user_frames': user_frame_count,
            'scores': comparison_result,
            'feedback': feedback,
            'skeleton_videos': {
                'reference': ref_skeleton_filename,
                'user': user_skeleton_filename,
                'reference_url': ref_video_url,
                'user_url': user_video_url
            }
        }

        result_path = os.path.join(app.config['DATA_FOLDER'], f'{session_id}_result.json')
        with open(result_path, 'w') as f:
            json.dump(result, f, indent=2)

        return jsonify({'success': True, 'session_id': session_id})

    except Exception as e:
        return jsonify({'error': f'Processing error: {str(e)}'}), 500


@app.route('/result/<session_id>')
def result(session_id):
    """Display comparison results for a given session."""
    result_path = os.path.join(app.config['DATA_FOLDER'], f'{session_id}_result.json')

    if not os.path.exists(result_path):
        flash('Results not found. Please process your videos first.', 'error')
        return redirect(url_for('upload'))

    with open(result_path, 'r') as f:
        result_data = json.load(f)

    return render_template('result.html', result=result_data)


@app.route('/videos/<filename>')
def serve_video(filename):
    """Serve skeleton videos from the temp/videos directory."""
    mimetype = 'video/webm' if filename.lower().endswith('.webm') else 'video/mp4'
    return send_from_directory(app.config['VIDEO_FOLDER'], filename,
                               mimetype=mimetype)


@app.route('/processed/<filename>')
def serve_processed(filename):
    """Legacy route - also serves from temp/videos for backwards compatibility."""
    mimetype = 'video/webm' if filename.lower().endswith('.webm') else 'video/mp4'
    return send_from_directory(app.config['VIDEO_FOLDER'], filename,
                               mimetype=mimetype)


@app.route('/download/<session_id>')
def download_result(session_id):
    """Download the result JSON file."""
    filename = f'{session_id}_result.json'
    return send_from_directory(app.config['DATA_FOLDER'], filename,
                               as_attachment=True, download_name=f'dance_result_{session_id}.json')


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n🩰  AI Dance Tutor is starting...")
    print("   Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True, host='127.0.0.1', port=5000)
