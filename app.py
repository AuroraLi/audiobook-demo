from flask import Flask, render_template, request, jsonify
import os
from google.cloud import texttospeech
from dotenv import load_dotenv

import random

import vertexai
from vertexai.generative_models import GenerativeModel

load_dotenv()

app = Flask(__name__)

# Configure Vertex AI
PROJECT_ID = os.environ.get('GCP_PROJECT')
LOCATION = os.environ.get('GCP_LOCATION')
vertexai.init(project=PROJECT_ID, location=LOCATION)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')

# Ensure the static directory exists
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

SCRIPTING_TIPS = """Punctuation for Pacing and Flow: Use periods for full stops and longer pauses, commas for shorter pauses, and ellipses (...) for deliberate pauses, hesitation, or dramatic effect. Hyphens (-) can also indicate brief pauses or sudden breaks in thought. Incorporating Pauses and Disfluencies: Strategic pauses, using punctuation like ellipses, commas, or hyphens, mimic natural human speech. While some models handle disfluencies (like "ums" and "uhs") automatically, understanding their role helps in crafting authentic-sounding scripts. Experimentation and Iteration: Re-synthesize messages with minor tweaks to punctuation, spacing, or word choice. Listen critically to pacing, flow, and tone, and consider trying different voices to find the best fit. Practical Scripting Tips: Read scripts aloud before synthesizing to identify awkward phrasing. Write conversationally using contractions and informal language. Match the tone and pacing to the context, and break down complex sentences into shorter, more manageable ones."""

def improve_text_with_gemini(text):
    model = GenerativeModel('gemini-2.5-flash')
    prompt = f"Improve the following text for a text-to-speech application without adding any extra texts at the beginning, using these tips:\n{SCRIPTING_TIPS}\n\nText to improve:\n{text}"
    response = model.generate_content(prompt)
    return response.text

@app.route('/improve-text', methods=['POST'])
def improve_text():
    data = request.get_json()
    text = data.get('text')
    improved_text = improve_text_with_gemini(text)
    return jsonify({'improved_text': improved_text})

@app.route('/')
def index():
    client = texttospeech.TextToSpeechClient()
    voices = client.list_voices().voices
    
    filtered_voices = [
        voice.name for voice in voices
        if ('en-US' in voice.name or 'en-GB' in voice.name) and
           ('Wavenet' in voice.name or 'Standard' in voice.name or 'Chirp' in voice.name)
    ]

    random.shuffle(filtered_voices)
    selected_voices = filtered_voices[:5]
    
    return render_template('index.html', voices=selected_voices)

@app.route('/generate-audio', methods=['POST'])
def generate_audio():
    data = request.get_json()
    text = data.get('text')
    tone = data.get('tone') # this is the voice name

    language_code = '-'.join(tone.split('-')[:2])

    voice = texttospeech.VoiceSelectionParams(
        language_code=language_code,
        name=tone
    )

    try:
        client = texttospeech.TextToSpeechClient()
        synthesis_input = texttospeech.SynthesisInput(text=text)
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )

        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )

        # Save the audio content to a file
        audio_file_path = os.path.join(STATIC_DIR, 'output.mp3')
        with open(audio_file_path, 'wb') as out:
            out.write(response.audio_content)

        return jsonify({'audio_path': 'static/output.mp3'})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
