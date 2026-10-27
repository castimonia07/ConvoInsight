from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions

source = "https://youtu.be/BOY65Sw8xL0"  # Replace with YouTube URL or local file path

# 1. Process input → audio chunks
chunks = process_input(source)
print("Audio chunks:", chunks)

# 2. Transcribe + translate
transcript = transcribe_all(chunks, translate=True)
print("\n===== TRANSCRIPT =====\n")
print(transcript)

# 3. Generate summary
summary = summarize(transcript)
title = generate_title(transcript)
print("\n===== SUMMARY =====\n")
print("Title:", title)
print("Summary:", summary)

# 4. Extract action items, decisions and questions
action_items = extract_action_items(transcript)
decisions = extract_decisions(transcript)
questions = extract_questions(transcript)
print("\n===== ACTION ITEMS =====\n")   
print(action_items)
print("\n===== DECISIONS =====\n")
print(decisions)
print("\n===== QUESTIONS =====\n")
print(questions)

