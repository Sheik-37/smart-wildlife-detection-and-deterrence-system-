import cv2
import numpy as np
import threading
import time
from flask import Flask, request
from pygame import mixer
import utils
import requests

app = Flask(__name__)
frames = {}
detections = {}  # Stores detection string for each camera

# Track info per camera: last detected animal, a confirmation count,
# last sent time to avoid repeats, and a path of cameras where the same animal was detected
camera_data = {}
# Example structure:
# camera_data[cam_id] = {
#   "animal": "lion",
#   "count": 2,
#   "last_sms_time": 0,
#   "path": ["cam2", "cam4"],
# }

# Configuration for SMS logic
SMS_API_KEY = "NXgTvwnbtmU2QH1lhdBpzxSfso0LD7r69YcGER8MekF4Ii3JuVY02avqFWVGJyQoDZ5NR8lITkMfLdBu" ##################
PHONE_NUMBER = "8778620904" #################
CONFIRMATION_REQUIRED = 3      # Wait for this many detections before sending SMS
REPEAT_INTERVAL_SEC = 60 * 10 # 10min       # Minimum time between sending SMS for same camera/animal

def send_sms(message):
    """Send SMS via Fast2SMS API: adjust params as needed."""

    url = "https://www.fast2sms.com/dev/bulkV2"

    querystring = { 
        "authorization": SMS_API_KEY, 
        "message": message, 
        "language": "english", 
        "route": "q", 
        "numbers": PHONE_NUMBER} 
    
    headers = { 
        'cache-control': "no-cache"
    } 

    try:
        response = requests.request("GET", url, headers=headers, params=querystring)
        print(f"SMS sent, response: {response.text}")
    except Exception as e:
        print(f"Failed to send SMS: {e}")

def play_alert():
    try:
        if not mixer.music.get_busy():
            mixer.music.load("alarm.mp3")
            mixer.music.play()
    except Exception as e:
        print(f"Warning: Couldn't play alert sound. Error: {e}")

def show_frames():
    while True:
        try:
            for cam_id, frame in frames.items():
                detection = detections.get(cam_id, None)
                # If an animal is detected, draw a red border and put text
                if detection:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 10)
                    cv2.putText(frame, detection, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow(f"Camera {cam_id}", frame)
        except Exception as e:
            print(f"\n\nError displaying frame: {e}\n\n")
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cv2.destroyAllWindows()

def detect_animals():
    while True:
        for cam_id, frame in frames.items():
            if frame is None:
                continue

            detection = utils.detect(frame)
            now = time.time()

            if cam_id not in camera_data:
                camera_data[cam_id] = {"animal": None, "count": 0, "last_sms_time": 0, "path": [f"cam{cam_id}"]}

            if detection:
                animal_name, confidence = detection
                detections[cam_id] = f"{animal_name}: {confidence*100:.1f}%"

                # Check if same animal is detected on this camera
                if camera_data[cam_id]["animal"] == animal_name:
                    camera_data[cam_id]["count"] += 1
                else:
                    # Reset to new animal
                    camera_data[cam_id]["animal"] = animal_name
                    camera_data[cam_id]["count"] = 1
                    camera_data[cam_id]["path"] = [f"cam{cam_id}"]  # Reset path for new animal

                # If enough confirmations & not sent SMS recently for same cam+animal
                if (camera_data[cam_id]["count"] >= CONFIRMATION_REQUIRED
                    and now - camera_data[cam_id]["last_sms_time"] > REPEAT_INTERVAL_SEC):
                    # Build path from camera_data and check if we can update it
                    # If the same animal was detected in different cameras, merge paths
                    for other_cam, data in camera_data.items():
                        if (other_cam != cam_id
                            and data["animal"] == animal_name
                            and data["count"] > 0):
                            # Merge path info
                            for p in data["path"]:
                                if p not in camera_data[cam_id]["path"]:
                                    camera_data[cam_id]["path"].append(p)

                    # Send SMS with full path
                    total_path = " -> ".join(camera_data[cam_id]["path"])
                    sms_text = f"!!Alert: Detected {animal_name} at {total_path}"
                    print("\n\n\nSMS:\n", sms_text, "\n\n\n")
                    send_sms(sms_text)
                    camera_data[cam_id]["last_sms_time"] = now

                # Show alert in console and play sound
                print(f"Detected {animal_name} in camera {cam_id}: {confidence*100:.1f}%")
                play_alert()
            else:
                # Clear detection info for this camera
                detections[cam_id] = None
        time.sleep(0.5)

threading.Thread(target=show_frames, daemon=True).start()
threading.Thread(target=detect_animals, daemon=True).start()

@app.route("/<int:cam_id>", methods=["POST"])
def receive_frame(cam_id):
    data = request.get_data()
    np_data = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(np_data, cv2.IMREAD_COLOR)
    frames[cam_id] = frame
    return "OK"

if __name__ == "__main__":
    mixer.init()
    print("Loading model...")
    utils.load_model("AnimalClassification.keras")
    app.run(host="0.0.0.0", port=5000, debug=True)