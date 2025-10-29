import threading
import queue
import time
import google.generativeai as genai
import pyttsx3
import speech_recognition as sr
from langdetect import detect
import cv2
import os

shutdown = threading.Event()  # Global event for stopping all threads
tts_queue = queue.Queue()

def tts_loop():
    engine = pyttsx3.init()
    while True:
        if shutdown.is_set():
            break
        try:
            msg = tts_queue.get(timeout=0.1)
            if msg == "QUIT":
                break
            if msg.strip():
                engine.say(msg)
                engine.runAndWait()
        except queue.Empty:
            continue

def speak(text):
    tts_queue.put(text)

# === chatbot section ===
genai.configure(api_key="AIzaSyDioiB7BtXgEzjWf2IMo1ltUy4fARu5afs")
model = genai.GenerativeModel("gemini-pro-latest")

def detect_language(text):
    try:
        return detect(text)
    except:
        return 'en'

def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        audio = recognizer.listen(source)
        try:
            text = recognizer.recognize_google(audio)
            print(f"You said: {text}")
            return text
        except sr.UnknownValueError:
            print("Sorry, could not understand.")
            return ""
        except sr.RequestError as e:
            print("Could not request results; {0}".format(e))
            return ""

def gemini_answer(question, target_lang=None):
    if target_lang and target_lang != 'en':
        prompt = f"Translate this to {target_lang}: {question}"
    else:
        user_lang = detect_language(question)
        if user_lang != 'en':
            prompt = f"Reply in {user_lang}: {question}"
        else:
            prompt = question
    response = model.generate_content([prompt])
    return response.text

def chatbot_main():
    print("Welcome to the AI Tutor with eye tracking & translation!")
    print("Type or say something in any language; type 'q' to quit.")
    print("To translate: use format 'translate to <lang_code>: <your text>'\n(e.g., 'translate to fr: hello')")
    while not shutdown.is_set():
        mode = input("Type 't' for text, 's' for speech input, or 'q' to quit: ").strip().lower()
        if mode == 'q':
            shutdown.set()
            break
        if mode == 't':
            user_input = input("You: ").strip()
        elif mode == 's':
            user_input = listen()
        else:
            print("Invalid choice.")
            continue

        if shutdown.is_set() or not user_input:
            continue

        if user_input.lower().startswith("translate to"):
            parts = user_input.split(":", 1)
            if len(parts) == 2:
                lang_part, text = parts[0], parts[1]
                lang_target = lang_part.split()[-1].strip()
                response = gemini_answer(text.strip(), target_lang=lang_target)
            else:
                response = "Please use the format: translate to <lang_code>: <text>"
        else:
            response = gemini_answer(user_input)

        print("Bot:", response)
        speak(response)

        if "bye" in user_input.lower():
            shutdown.set()
            break

# === Eye tracking and distraction warning section ===
def monitor_gaze():
    face_cascade = cv2.CascadeClassifier('D:/Coding/AI_Hackathon/haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('D:/Coding/AI_Hackathon/haarcascade_eye.xml')
    cap = cv2.VideoCapture(0)
    AWAY_THRESHOLD = 10
    away_since = None

    while not shutdown.is_set():
        ret, img = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        eyes_detected = False

        for (x,y,w,h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)
            if len(eyes) >= 1:
                eyes_detected = True
                break

        if not eyes_detected:
            if away_since is None:
                away_since = time.time()
            elif time.time() - away_since >= AWAY_THRESHOLD:
                msg = "Please focus on the screen!"
                print(msg)
                speak(msg)
                time.sleep(2.5) #############
                away_since = time.time()
        else:
            away_since = None

        cv2.imshow('Eye Presence Tracking', img)
        # End program gracefully if user closes webcam window
        if cv2.waitKey(30) & 0xFF == 27:
            shutdown.set()
            break

    cap.release()
    cv2.destroyAllWindows()

# === Main entrypoint: run all threads ===
if __name__ == "__main__":
    tts_thread = threading.Thread(target=tts_loop, daemon=True)
    tts_thread.start()
    t1 = threading.Thread(target=chatbot_main)
    t2 = threading.Thread(target=monitor_gaze)
    t1.start()
    t2.start()
    t1.join()
    shutdown.set()
    t2.join()
    tts_queue.put("QUIT")
    tts_thread.join()
    try:
        cv2.destroyAllWindows()
    except:
        pass

