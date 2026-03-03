import google.generativeai as genai
import os

# Put your API key here temporarily
genai.configure(api_key="AIzaSyBk5MLhkw7biLAriZw07iCHN7L40NOxoOg")

for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)