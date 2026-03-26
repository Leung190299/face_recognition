import os
import cv2
import face_recognition
import numpy as np
import base64
from flask import Flask, render_template, request, redirect, url_for, jsonify, Response, flash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "secret_key_for_flash_messages"
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['KNOWN_FACES_DIR'] = 'known_faces'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['KNOWN_FACES_DIR'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def load_known_faces():
    known_face_encodings = []
    known_face_names = []
    
    if not os.path.exists(app.config['KNOWN_FACES_DIR']):
        return [], []

    for filename in os.listdir(app.config['KNOWN_FACES_DIR']):
        if allowed_file(filename):
            path = os.path.join(app.config['KNOWN_FACES_DIR'], filename)
            try:
                image = face_recognition.load_image_file(path)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    known_face_encodings.append(encodings[0])
                    known_face_names.append(os.path.splitext(filename)[0].replace('_', ' '))
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    
    return known_face_encodings, known_face_names

# Initial load
KNOWN_ENCODINGS, KNOWN_NAMES = load_known_faces()

def refresh_known_faces():
    global KNOWN_ENCODINGS, KNOWN_NAMES
    KNOWN_ENCODINGS, KNOWN_NAMES = load_known_faces()

def gen_frames():
    camera = cv2.VideoCapture(0)
    process_this_frame = True

    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            # Convert BGR to RGB
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            if process_this_frame:
                face_locations = face_recognition.face_locations(rgb_small_frame)
                face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

                face_names = []
                for face_encoding in face_encodings:
                    name = "Unknown"
                    if KNOWN_ENCODINGS:
                        matches = face_recognition.compare_faces(KNOWN_ENCODINGS, face_encoding)
                        face_distances = face_recognition.face_distance(KNOWN_ENCODINGS, face_encoding)
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = KNOWN_NAMES[best_match_index]
                    
                    face_names.append(name)

            process_this_frame = not process_this_frame

            # Display results
            for (top, right, bottom, left), name in zip(face_locations, face_names):
                # Scale back up
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return render_template('video.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name', '').strip().replace(' ', '_')
        if not name:
            flash("Name is required")
            return redirect(request.url)

        # Handle file upload
        file = request.files.get('file')
        
        # Handle base64 image data (capture)
        image_data = request.form.get('image_data')

        if not file and not image_data:
            flash("No image provided. Please upload a file or capture from video.")
            return redirect(request.url)

        filename = secure_filename(name + ".jpg")
        filepath = os.path.join(app.config['KNOWN_FACES_DIR'], filename)

        if file and allowed_file(file.filename):
            file.save(filepath)
        elif image_data:
            try:
                # Remove header if present
                if ',' in image_data:
                    image_data = image_data.split(',')[1]
                
                with open(filepath, "wb") as f:
                    f.write(base64.b64decode(image_data))
            except Exception as e:
                flash(f"Error saving captured image: {e}")
                return redirect(request.url)
        else:
            flash("Invalid file format")
            return redirect(request.url)

        # Refresh the cache
        refresh_known_faces()
        flash(f"Successfully registered {name.replace('_', ' ')}")
        return redirect(url_for('index'))
            
    return render_template('register.html')

@app.route('/recognize', methods=['POST'])
def recognize():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Use the fresh cache (or reload if needed, but we have global cache now)
        # For static upload, we can reload to be absolutely sure, but global refresh should handle it.
        
        # Load the uploaded image
        unknown_image = face_recognition.load_image_file(filepath)
        
        # Find all face locations and encodings in the unknown image
        face_locations = face_recognition.face_locations(unknown_image)
        face_encodings = face_recognition.face_encodings(unknown_image, face_locations)
        
        # Open CV image for drawing boxes
        img = cv2.imread(filepath)
        results = []
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            name = "Unknown"
            if KNOWN_ENCODINGS:
                matches = face_recognition.compare_faces(KNOWN_ENCODINGS, face_encoding)
                face_distances = face_recognition.face_distance(KNOWN_ENCODINGS, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = KNOWN_NAMES[best_match_index]
            
            results.append({"name": name, "location": [top, right, bottom, left]})
            
            # Draw box around face
            cv2.rectangle(img, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.putText(img, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        
        # Save the result image
        result_filename = 'result_' + filename
        result_filepath = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
        cv2.imwrite(result_filepath, img)
        
        return render_template('results.html', 
                               original_img=filename, 
                               result_img=result_filename, 
                               results=results)

    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, port=5001)
