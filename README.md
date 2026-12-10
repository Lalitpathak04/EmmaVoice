# EmmaVoice
Phone &amp; chat assistant for medicals 
cd ~/VsCodeProjects/EmmaVoice
source .venv/bin/activate
PYTHONPATH=src python -m speech_to_speech.realtime_server

cd ~/VsCodeProjects/EmmaVoice
source .venv/bin/activate
PYTHONPATH=.:src python -m gp_reception.client

