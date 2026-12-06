import os
import time
import requests
import base64
from dotenv import load_dotenv
import subprocess
from pydantic import BaseModel, Field
from typing import Annotated, Literal, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from google.api_core import exceptions
import json
import pandas as pd
import re
from fuzzywuzzy import fuzz
from pymongo import MongoClient
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import random


load_dotenv()
GOOGLE_API_KEYS = [
    os.getenv(f'GOOGLE_API_KEY_{i}') or os.getenv('GOOGLE_API_KEY') 
    for i in range(1, 21)
]
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

LOGIN_URL = "https://samwad.iotcom.io/api/applogin"
CALLDATA_URL = "https://samwad.iotcom.io/callData"
BASE_AUDIO_URL = "https://samwad.iotcom.io/recording/recording"

USERNAME = "srkh"
PASSWORD = "RahulSR@789"

DATABASE_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017/Auto_Call_Auditor")
TEMP_DIR = "input_file"
os.makedirs(TEMP_DIR, exist_ok=True)
SLEEP_BETWEEN_CALLS = 10  

_DOCTOR_DF_CACHE = None
_DB_CONNECTION_FAILED = False

progress_lock = Lock()
processed_count = 0
total_files = 0
class MinimalMasterChecklist(BaseModel):
    # Active Listening & Comprehension
    not_distracted: Annotated[bool, Field(description="True if agent was focused and NOT heard talking to peers.")]
    paraphrased_correctly: Annotated[bool, Field(description="True if agent accurately understood caller's spoken words,queries and False if it Paraphrassed different information compared to what the caller said.")]
    understood_emotional_needs: Annotated[bool, Field(description="True if agent understood customer's stated needs and emotional tone and also mention how did you catch the emotional tone of the customer.")]
    
    # Empathy & Rebuttal
    supportive_tone: Annotated[bool, Field(description="True if tone was genuinely understanding and supportive, not robotic.")]
    handled_with_justifications: Annotated[bool, Field(description="True if handled rebuttals well with right justifications, or no rebuttal occurred.")]
    transparent_info: Annotated[bool, Field(description="True if agent Displayed complete transparency and truthfulness in the information to gain Patient or Caller trust and nutralising him.")]
    
    # Conversational Ability
    grammatically_correct: Annotated[bool, Field(description="True if agent used grammatically correct statements and high fluency.")]
    simple_phrasing: Annotated[bool, Field(description="True if agent phrased statements with simple and right words for the patient or caller to understand.")]
    no_slangs_or_jargons: Annotated[bool, Field(description="True if agent did NOT use colloquial terms, slangs, or jargons.")]
    confident_and_clearly_able_to_atriculate: Annotated[bool, Field(description="True if agent was confident and was clearly able to articulate all the necessary information")]
    demonstrated_good_pronounciation_skills:Annotated[bool,Field(description="True if agent Demonstrated good pronunciation skills and accent without MTI")]
    

    # Details & Probing
    aware_of_case_history: Annotated[bool, Field(description="True if Had complete understanding of the case before calling the Patient or Caller (Patient history / Patient status).")]
    picks_up_emotional_hints: Annotated[bool, Field(description="True if agent picked up hints from caller emotions and addressed them.")]
    relevant_probing: Annotated[bool, Field(description="True Asked enough & relevant probing questions to understand the needs of the Patient or Caller.")]
    only_necessary_details: Annotated[bool, Field(description="True if information gained was only necessary details.")]

    # Complete Info
    addressed_all_queries: Annotated[bool, Field(description="True if agent addressed all queries completely and shared correct and complete information.")]
    
    #Calmness and professional etiquette
    maintained_calmness:Annotated[bool,Field(description="True if agent maintained calmness and professional etiquette throughout the call")]
    
    #proactive problem solving 
    proactive_problem_solving: Annotated[
    bool,
    Field(description="True if agent demonstrated strong intent to resolve the issue by going beyond basic steps, offering multiple solutions, or taking ownership of resolution.")]
    
    clear_closing_etiquette: Annotated[bool, Field(description="True if agent's closing was clear, moderate pace, NO rushing, and had pauses between sentences. False if they sounded like they were in a hurry to disconnect.")]
    
    
    
def get_auth_token():
    token=None
    response = requests.post(LOGIN_URL, json={"username": USERNAME, "password": PASSWORD})
    if response.status_code == 200:
        token=response.json().get("token")
        print(response.json().get("token"))
    return token

def fetch_call_data(token,start_date,end_date):
    headers = {"Authorization": f"Bearer {token}"}
    body = {"startdate": start_date, "enddate": end_date}
    
    response = requests.post(CALLDATA_URL, json=body, headers=headers)
    if response.status_code == 200:
        data = response.json()
        call_list = data.get("result") or data.get("data") or []
        return call_list
    return []

def filter_calls_with_bridge_id(call_list):
    call_with_call_id=[item for item in call_list if 'bridgeID' in item ]
    call_with_call_id=[item for item in call_with_call_id if 'Disposition' not in item or item['Disposition'].lower()=="connected" ]
    return call_with_call_id

def download_audio_files(call_list, token):
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    downloaded_files = []
    call_ids = [call.get('bridgeID') for call in call_list if call.get('bridgeID')][:3]
    
    print(f"\n{'='*60}")
    print(f"Total call recordings available: {len(call_ids)}")
    print(f"Starting audio download for all {len(call_ids)} calls")
    print(f"{'='*60}\n")
    
    for idx, callid in enumerate(call_ids):
        url = f"{BASE_AUDIO_URL}{callid}.wav"
        local_path = os.path.join(TEMP_DIR, f"{callid}.wav")
        headers = {"Authorization": f"Bearer {token}"}

        try:
            print(f"⬇ [{idx+1}/{len(call_ids)}] Downloading: {callid}.wav")
            response = requests.get(url, headers=headers, stream=True)
            
            if response.status_code == 200:
                with open(local_path, "wb") as f:
                    f.write(response.content)
                
                file_size = os.path.getsize(local_path) / (1024 * 1024)
                print(f"  ✓ Downloaded: {file_size:.2f} MB")
                downloaded_files.append(local_path)
            else:
                print(f"  ✗ Failed: Status {response.status_code}")
                if response.status_code == 401:
                    print('  ✗ Unauthorized token')
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
        
        time.sleep(0.5)
    
    print(f"\n{'='*60}")
    print(f"Download complete: {len(downloaded_files)}/{len(call_ids)} files")
    print(f"{'='*60}\n")
    
    return downloaded_files

def enhance_audio(input_path):
    
    enhanced_path = input_path.replace(".wav", "_clean.wav")
    enhanced_path = enhanced_path.replace("./input_file", "./enhanced_audio")
    
    os.makedirs("./enhanced_audio", exist_ok=True)
    
    if os.path.exists(enhanced_path):
        return enhanced_path

    print(f"   ✨ Enhancing Audio...")
    
    try:
        command = [
            "ffmpeg", "-y", "-i", input_path,
            "-af", "highpass=f=200, lowpass=f=3000, dynaudnorm", 
            "-ar", "16000", 
            "-ac", "1",     
            enhanced_path
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return enhanced_path
        
    except FileNotFoundError:
        print("FFMPEG not installed.")
        return input_path
    except Exception as e:
        print(f"{e}. Using original.")
        return input_path

class Line(BaseModel):
    text: Annotated[str, Field(..., description="What line did the speaker say")]
    speaker: Annotated[Literal["Agent", "Customer"], Field(..., description="Who said this line")]
    start_time: Annotated[str, Field(..., description="time in MM:SS format")]
    end_time: Annotated[str, Field(..., description="time in MM:SS format")]

class Convo(BaseModel):
    conversation: Annotated[List[Line], Field(..., description="Full conversation")]
    hold_time: Annotated[int, Field(..., description="Duration in seconds from hold initiation until Customer speaks, else '0'")]
    
class FinalOutput(BaseModel):
    transcript:Convo
    evaluation:MinimalMasterChecklist

def process_single_audio_file(file_path, api_key, file_index):
    global processed_count, total_files
    
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            api_key=api_key,
            temperature=0
        )
        structured_llm = llm.with_structured_output(FinalOutput)
        
        prompt = """
        Transcribe this COMPLETE audio call from the VERY FIRST sound to the VERY LAST sound.
        
        LANGUAGE: Hinglish only.(not in pure hindi)
        
        SPEAKERS:
        - First speaker may be Agent or Customer - identify carefully
        - Create SEPARATE lines for each speaker
        - NEVER merge different speakers into one line
        
        OVERLAPPING SPEECH (CRITICAL):
        When both speakers talk at the same time:
        1. Create TWO separate Line entries (one for Agent, one for Customer)
        2. Use the SAME start_time and end_time for both
        3. Set is_overlap=True for both lines
        4. Transcribe what EACH speaker said individually
        
        
        Example of overlap:
        [00:10] Agent says "aap suniye" while Customer says "haan bol raha"
        Output as:
        - Line 1: speaker="Agent", text="aap suniye", start="00:10", end="00:11", is_overlap=True
        - Line 2: speaker="Customer", text="haan bol raha", start="00:10", end="00:11", is_overlap=True
        
        INITIAL AUDIO:
        - Pay special attention to the FIRST 5 seconds
        - Do NOT skip opening greetings like "Namaskar", "Hello"
        - Agent often starts with hospital name: "SR Kalla Hospital se"
        
        HOLD DETECTION:
        - Detect: "hold pe rahiye", "wait kijiye", "check karta hoon"
        - Count seconds until Customer speaks
        - Ignore immediate fillers
        
        Transcribe EVERYTHING from first sound to last sound.
        
        -Do a check whether agent speaks calmly with the customer and also maintained professional etiquette throughout the call.
        -Check whether agent is confident and is able to articulate the necssary information
        
        IMPORTANT:
        - Mark TRUE only if behavior is clearly demonstrated.
        - Do NOT assume or infer without evidence
        """        
        with open(file_path, "rb") as f:
            audio_data = base64.b64encode(f.read()).decode("utf-8")
            
        mime_type = "audio/wav" if file_path.endswith('.wav') else "audio/mp3"
        
        response = structured_llm.invoke([
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "media", 
                        "mime_type": mime_type, 
                        "data": audio_data
                    }
                ]
            )
        ])
        response_dict = response.model_dump()
        call_id = os.path.basename(file_path).split('.')[0]
        response_dict['call_id'] = call_id
        
        with progress_lock:
            processed_count += 1
            print(f"👍 Processed [{processed_count}/{total_files}]: {call_id}")
        
        return response_dict
        
    except Exception as e:
        if "429" in str(e) or "ResourceExhausted" in str(e):
            return "KEY_EXHAUSTED"
        
       
                
                
      
            
        print(f"X Error processing {os.path.basename(file_path)}: {str(e)}")
        return None

def process_audio_files_parallel():
    global processed_count, total_files
    processed_count = 0
    
    
    files = [f for f in os.listdir('./input_file') if f.endswith('.wav') or f.endswith('.mp3')]
    total_files = len(files)
    data = []

    print(f"Starting Sequential Processing with Dynamic Key Switching...")

    current_key_idx = 0 # EDITED: Track the active key index across all files
    for idx, file in enumerate(files):
        file_path = f"./input_file/{file}"
        
        while True: # EDITED: Retry loop for the specific file if a key is exhausted
            api_key = GOOGLE_API_KEYS[current_key_idx]
            result = process_single_audio_file(file_path, api_key, idx)
            
            if result == "KEY_EXHAUSTED":
                current_key_idx = (current_key_idx + 1) % len(GOOGLE_API_KEYS)
                print(f"🔄 Key Exhausted. Switching to next key: ...{api_key[-5:]}")
                time.sleep(2) # Short buffer before retrying
                continue
            
            if result:
                data.append(result)
            
            print("Sleeping!!!!!!\n")
            time.sleep(8) 
            break 

    return data

def save_output_json(data):
    os.makedirs("./processed_reports", exist_ok=True)
    with open(f"./processed_reports/output.json","w") as f:
        json.dump(data,f)

def extract_agent_conversations(data):
    for item in data:
        convo=""
        for line in item['transcript']['conversation']:
            if(line['speaker']=='Agent'):
                convo+=f"{line['speaker']}: {line['text']} \n "
        item['agent_convo']=convo

def convert_conversations_to_text(data):
    for item in data:
        convo=""
        for line in item['transcript']['conversation']:
            convo+=f"{line['speaker']}: {line['text']} \n "
        item['conversation']=convo

def evaluate_bank_info(conversation_data, db_client):
    global _DOCTOR_DF_CACHE, _DB_CONNECTION_FAILED

    if _DB_CONNECTION_FAILED:
        return 0, "Bank Info Skipped: Database unreachable"

    full_transcript = ""
    customer_transcript = ""
    
    if isinstance(conversation_data, list):
        for line in conversation_data:
            speaker = str(line.get('speaker', '')).lower()
            text_content = str(line.get('text', '')).lower()
            full_transcript += text_content + " "
            if 'customer' in speaker:
                customer_transcript += text_content + " "
    else:
        full_transcript = str(conversation_data).lower()
        customer_transcript = full_transcript 

    is_cash = any(word in customer_transcript for word in ["cash", "nagad", "nakkad", "paise"])
    is_non_cash = any(word in customer_transcript for word in ["online", "upi", "paytm", "gpay", "phone pe", "card", "digital", "transfer", "rghs", "scheme"])

    if _DOCTOR_DF_CACHE is None:
        try:
            print("Getting the doctor schedule ready...")
            db = db_client['Auto_Call_Auditor']
            doctor_collection = db['DoctorSchedule']
            doctors = list(doctor_collection.find({}, {'_id': 0}))
            _DOCTOR_DF_CACHE = pd.DataFrame(doctors)
            _DOCTOR_DF_CACHE['clean_name'] = _DOCTOR_DF_CACHE['DoctorName'].astype(str).str.lower().str.replace(r'dr\.?\s*', '', regex=True).str.strip()
            print("Doctor database is loaded.")
        except Exception as e:
            print("Connection to the database failed.")
            _DB_CONNECTION_FAILED = True
            return 0, "Bank Info: DB Connection Failed"

    df = _DOCTOR_DF_CACHE
    if df.empty: return 0, "Bank Info: DB Empty"

    best_match_row = None
    for index, row in df.iterrows():
        if re.search(r'\b' + re.escape(row['clean_name'].split()[0]) + r'\b', full_transcript):
            best_match_row = row
            break 

    if best_match_row is None:
        print("I couldn't find a doctor name in this call.")
        return 0, "Bank Info: No registered doctor mentioned"

    if is_non_cash and not is_cash:
        print(f"Non-Cash/Scheme call confirmed by customer. Doctor {best_match_row['DoctorName']} verified. Passing.")
        return 33, ""

    db_dept = str(best_match_row.get('Department', '')).lower()
    db_days = str(best_match_row.get('OPD_Days', '')).lower()
    db_time = str(best_match_row.get('OPD_Timings', '')).lower()
    db_fees = str(best_match_row.get('Consultation_Fees', '')).lower()

    errors = []

    if is_cash:
        print(f"Cash payment mentioned by customer. Checking full details for {best_match_row['DoctorName']}...")
        
        db_time_match = re.search(r'\d+', db_time)
        if db_time_match:
            start_hour = str(int(db_time_match.group()))
            if start_hour not in full_transcript:
                errors.append(f"Wrong Time (Correct: {start_hour})")

        db_fee_match = re.search(r'\d+', db_fees)
        if db_fee_match:
            fee_amt = db_fee_match.group()
            if fee_amt not in full_transcript:
                errors.append(f"Incorrect Fees (Correct: {fee_amt})")

        if db_days and db_days not in ['nan', '-', '']:
            db_days_clean = db_days.replace("to", " ").lower()
            if not any(day[:3] in full_transcript for day in db_days_clean.split()):
                errors.append("Wrong OPD Days")

        """if db_dept and db_dept not in ['nan', '-', '']:
            if db_dept not in full_transcript:
                errors.append("Wrong Department")"""

    if errors:
        print(f"Verification failed: {', '.join(errors)}")
        return 0, f"Bank Info Training: {', '.join(set(errors))}"
    
    print(f"Everything looks correct for {best_match_row['DoctorName']}.")
    return 33, ""
    
# def run_master_llm_checks(transcript: str, api_key: str) -> dict:
#     try:
#         llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key, temperature=0)
#         structured_llm = llm.with_structured_output(MinimalMasterChecklist)
#         prompt = f"Evaluate this call transcript strictly for these contextual booleans.\nTranscript: {transcript}"
#         response = structured_llm.invoke([HumanMessage(content=prompt)])
#         return response.model_dump()
#     except Exception as e:
#         print(f"LLM Error: {str(e)}")
#         # Default to False on failure to prevent crashes
#         return {key: False for key in MinimalMasterChecklist.model_fields.keys()}
    
def add_conversation_text(data):
    for item in data:
        convo = ""
        for line in item['transcript']['conversation']:
            convo += f"{line['speaker']}: {line['text']}\n"
        item['conversation_text'] = convo


    
def calculate_complete_scorecard(llm_checks: dict, db_system_actions_passed: bool, conversation=None):

    if not conversation:
        conversation = []

    # =========================
    # 1. BUILD TEXT (for NLP/LLM)
    # =========================
    conversation_text = "\n".join(
        [f"{line['speaker']}: {line['text']}" for line in conversation]
    )
    

    agent_lines = [line for line in conversation if line["speaker"] == "Agent"]
    customer_lines = [line for line in conversation if line["speaker"] == "Customer"]

    agent_transcript = " ".join([l["text"] for l in agent_lines]).lower()
    customer_transcript = " ".join([l["text"] for l in customer_lines]).lower()
    first_transcript = " ".join([l["text"] for l in agent_lines[:5]]).lower()
    last_transcript = " ".join([l["text"] for l in agent_lines[-5:]]).lower()

    # =========================
    # 2. OPENING TIME
    # =========================
    if agent_lines:
        mins, secs = map(int, agent_lines[0]["start_time"].split(":"))
        total_open_sec = mins * 60 + secs
        print(total_open_sec)
    else:
        total_open_sec = 999

    is_opened_lessthan5 = total_open_sec <= 5

    # =========================
    # 3. WORKING PHRASES
    # =========================
    working_phrases = [
    "ek minute dijiye",
    "kripya ek minute dijiye",
    "thodi der dijiye main check karta hoon",
    "main aapki details check kar raha hoon",
    "main aapka record dekh raha hoon",
    "main verify kar leta hoon",
    "main system me check kar raha hoon",
    "aap line par bane rahiye main check karta hoon",
    "kripya thodi der wait kijiye main verify karta hoon"
    ]

    # =========================
    # 4. VALID DELAY CHECK
    # =========================
    valid_delay = True

    for i in range(1, len(conversation)):
        prev = conversation[i-1]
        curr = conversation[i]

        if prev["speaker"] == "Customer":
            pm, ps = map(int, prev["end_time"].split(":"))
            cm, cs = map(int, curr["start_time"].split(":"))

            gap = (cm*60 + cs) - (pm*60 + ps)
        

            if gap > 5:
                if any(p in prev["text"].lower() for p in working_phrases):
                    continue
                else:
                    valid_delay = False
                    break

    # =========================
    # 5. INTERRUPTION CHECK
    # =========================
    is_overlap = False

    for i in range(1, len(conversation)):
        prev = conversation[i-1]
        curr = conversation[i]

        if prev["speaker"] == "Customer" and curr["speaker"] == "Agent":
            pm, ps = map(int, prev["end_time"].split(":"))
            cm, cs = map(int, curr["start_time"].split(":"))

            gap = (cm*60 + cs) - (pm*60 + ps)

            if gap < 0:
                is_overlap = True
                break
            
    is_spontaneous_and_high_engagement=False
    for i in range(1, len(conversation)):
        prev = conversation[i-1]
        curr = conversation[i]

        if prev["speaker"] == "Customer" and curr["speaker"] == "Agent":
            pm, ps = map(int, prev["end_time"].split(":"))
            cm, cs = map(int, curr["start_time"].split(":"))

            gap = (cm*60 + cs) - (pm*60 + ps)

            if gap < 2 and gap>0:
                is_spontaneous_and_high_engagement = True
                continue
            
            
# NO DEAD AIR CHECK (10–20 sec without justification)

    no_dead_air = True

    DEAD_AIR_MIN = 10
    DEAD_AIR_MAX = 20

    for i in range(1, len(conversation)):
        prev = conversation[i - 1]
        curr = conversation[i]

        # Only when agent spoke last
        if prev["speaker"] != "Agent":
            continue

        pm, ps = map(int, prev["end_time"].split(":"))
        cm, cs = map(int, curr["start_time"].split(":"))

        gap = (cm * 60 + cs) - (pm * 60 + ps)

        # Check dead air range
        if DEAD_AIR_MIN <= gap <= DEAD_AIR_MAX:
            prev_text = prev["text"].lower()

            # justification check
            justified = any(p in prev_text for p in working_phrases) or \
                        any(p in prev_text for p in hold_phrases)

            if not justified:
                no_dead_air = False
                break
                
                
    #long_pauses
    no_long_pauses=True
    filler_words=["umm","hmm"]
    
    for i in range(1, len(conversation)):
        prev = conversation[i-1]
        curr = conversation[i]

        if prev["speaker"] == "Customer" and curr["speaker"] == "Agent":
            pm, ps = map(int, prev["end_time"].split(":"))
            cm, cs = map(int, curr["start_time"].split(":"))

            gap = (cm*60 + cs) - (pm*60 + ps)
            filler_count=sum(curr["text"].lower().count(word) for word in filler_words )

            if gap < 2 and gap>0 and filler_count <2:
                no_long_pauses=False
                break 
    
            
    
            
            
    

    # =========================
    # 6. PHRASE LISTS
    # =========================
    greetings_list = ['namaste', 'namaskar', 'good morning', 'good afternoon', 'hello']
    brand_list = ['srkalla', 'srk', 'hospital']
    name_list = ['mera naam', 'this is', 'my name']

    energetic_words = [
        "kaise madad kar sakta hoon", "kaise help kar sakta hoon",
        "how can i help you today", "aapki madad ke liye hoon",
        "main aapki help ke liye hoon", "main assist karne ke liye hoon",
        "happy to help", "glad to assist", "zarur help karenge",
        "bilkul madad karenge", "please batayein", "kaise assist kar sakta hoon",
        "aap batayein", "ji batayein", "sure sir", "sure ma’am",
        "definitely help karenge"
    ]

    customer_frustration_list = ['pehle hi bata', 'kaha na', 'kaha to', 'sunai nahi', 'repeat']
    agent_repeat_list = ['phir se bata', 'wapas', 'kya kaha', 'repeat karna', 'awaz nahi']
    verbal_nods_list = ['ji ', 'haan', 'okay', 'theek hai', 'bilkul', 'right']

    empathy_list = ['Maafi chahte hain delay ke liye',
                    'Sorry, thodi inconvenience hui hai',
                    'Humein khed hai iske liye',
                    'Bahut afsos hai aapko takleef',
                    'Sorry, abhi turant dekhte hain']
    pleasantries_list = ['please', 'kripya', 'thank you', 'dhanyawad', 'shukriya', 'may i']
    assurances_list = ['nishchint', 'chinta mat', 'madad kar', 'help you', 'solve', 'resolve', 'sahayata']
    alternatives_list = ['online', 'app', 'website', 'link', 'whatsapp', 'sms', 'self serve']

    tat_list = ['ghante', 'hours', 'din', 'days', 'minutes', 'kal tak', 'aaj tak']

    closing_thanks_list = ['thank you', 'dhanyawad', 'shubh din', 'take care']
    closing_assist_list = ['anything else', 'aur koi sahayata', 'aur kuch help']
    
    hold_phrases = [
        # Permission + reason + duration (best case)
        "kya main aapko ek minute ke liye hold par rakh sakta hoon taki main aapki details check kar sakun",
        "kya main aapko do minute ke liye hold par rakh sakti hoon taki main system me verify kar sakun",
        "kya main aapko thodi der hold par rakhun taki main aapka record check kar sakun",

        # Slight variations
        "main aapko ek minute hold par rakhta hoon taki main check kar sakun",
        "main aapko do minute ke liye hold par rakhti hoon taki main verify kar sakun",
        "kripya ek minute hold par rahiye main aapki details check karta hoon",
        "please ek minute hold kariye main aapka record verify karta hoon",
    ] 
    
    hold_refresh=[
    "thank you for holding",
    "hold par rehne ke liye dhanyawad",
    "wait karne ke liye shukriya",
    "thanks for your patience",
    "line par bane rehne ke liye apka dhanyawad"   
    ]
    
    proper_transfer_phrase=[
        "apke number likh liya hai",
        "number note kijiye",
        
    ]
    
    background_noise=["mai apko sun nahi pa raha hun","apke background me kafi shor hai","apki awaz clear nahi a rahi hai"]
    # =========================
    # 7. NLP CHECKS
    # =========================
    has_greet = any(p in first_transcript for p in greetings_list)
    has_brand = any(p in first_transcript for p in brand_list)
    has_name = any(p in first_transcript for p in name_list+["patient ka naam","apka naam"]) 
    has_opened_enthusiastic = any(p in first_transcript for p in energetic_words)
    has_hold=any(phrase in agent_transcript for phrase  in hold_phrases)
    hold_refresh_followed=any(phrase in agent_transcript for phrase in hold_refresh)
    has_followed_proper_tranfer=any(phrase in agent_transcript for phrase in proper_transfer_phrase )

    not_made_to_repeat = not any(p in customer_transcript for p in customer_frustration_list +background_noise)
    has_verbal_nods = sum(agent_transcript.count(n) for n in verbal_nods_list) >= 3
    necessary_repeats = any(p in agent_transcript for p in agent_repeat_list)

    has_base_empathy = any(p in agent_transcript for p in empathy_list)
    no_inappropriate_apology = sum(agent_transcript.count(w) for w in ['sorry', 'maaf', 'khed']) <= 3

    used_pleasantries = any(p in agent_transcript for p in pleasantries_list)
    provided_assurances = any(p in agent_transcript for p in assurances_list)
    shared_alternatives = any(p in agent_transcript for p in alternatives_list)

    has_tat = any(p in agent_transcript for p in tat_list)
    has_closing_thanks = any(p in last_transcript for p in closing_thanks_list)
    has_closing_assist = any(p in last_transcript for p in closing_assist_list)
    
    #asking available info 
    REDUNDANT_FIELDS = [
    # Name
    "name", "naam", "aapka naam", "patient name",

    # DOB / Age
    "dob", "date of birth", "birth date", "janam tareekh",
    "janam date", "date of birth kya hai", "age", "umar",

    # Phone
    "phone", "mobile", "mobile number", "phone number",
    "contact number", "number", "aapka number",

    # Appointment
    "appointment", "booking", "slot", "appointment date",
    "booking date", "appointment kab hai",

    # Patient ID
    "patient id", "uhid", "id number", "patient number",
    "registration number",

    # Address
    "address", "ghar ka address", "location", "address kya hai",

    # Email
    "email", "email id", "mail id", "email address"
    ]
    asked_already_available_info=any(field in agent_transcript and any(q in agent_transcript for q in ["bata", "tell", "provide"]) for field in REDUNDANT_FIELDS)
    
    # =========================
    # 8. SCORING SCHEMA (UNCHANGED)
    # =========================
    scoring_schema = {
        "1. Opened Appropriately": {
            "behaviors": {
                "greetings_and_brand": {"passed": has_greet and has_brand, "weight": 1.25},
                "name_exchange": {"passed": has_name, "weight": 1.25},
                "opened_within_5_sec":{"passed":is_opened_lessthan5,"weight":1.25},
                "displayed_enthusiasm":{"passed":has_opened_enthusiastic,"weight":1.25}
            }
        },
        "2. Active Listening": {
            "behaviors": {
                "not_made_to_repeat": {"passed": not_made_to_repeat, "weight": 1},
                "not_distracted": {"passed": llm_checks.get('not_distracted', False), "weight": 1},
                "acknowledged_with_nods": {"passed": has_verbal_nods, "weight": 1},
                "more_than_5_secs_delay": {"passed": valid_delay, "weight": 1},
                "no_long_pauses_while_responding":{"passed":no_long_pauses,"weight":1}
            }
        },
        "3. Comprehension Ability": {
            "behaviors": {
                "paraphrased_correctly": {"passed": llm_checks.get('paraphrased_correctly', False), "weight": 2.67},
                "necessary_repeats": {"passed": necessary_repeats, "weight": 2.67},
                "understood_emotional_needs": {"passed": llm_checks.get('understood_emotional_needs', False), "weight": 2.67}
            }
        },
        "4. Apologised or Empathised": {
            "behaviors": {
                "used_apology_right_spirit": {"passed": has_base_empathy, "weight": 1.67},
                "no_inappropriate_apology": {"passed": no_inappropriate_apology, "weight": 1.67},
                "supportive_tone": {"passed": llm_checks.get('supportive_tone', False), "weight": 1.67}
            }
        },
        "5. Courtesy and Professionalism": {
            "behaviors": {
                "used_pleasantries": {"passed": used_pleasantries, "weight": 2.67},
                "displayed_calmness":{"passed":llm_checks.get("maintained_calmness",False),"weight":2.67},
                "was_interupting":{"passed":not is_overlap,"weight":2.67}
            }
        },
        "6. Handled Rebuttal": {
            "behaviors": {
                "handled_with_justifications": {"passed": llm_checks.get('handled_with_justifications', False), "weight": 4},
                "transparent_info": {"passed": llm_checks.get('transparent_info', False), "weight": 4}
            }
        },
        "7. Willingness to Help": {
            "behaviors": {
                "displayed_appropriate_willigness":{"passed":llm_checks.get('proactive_problem_solving',False),"weight":2.67},
                "shared_alternatives": {"passed": shared_alternatives, "weight": 2.67},
                "provided_assurances": {"passed": provided_assurances, "weight": 2.67}
            }
        },
        "8.Avoided dead air and hold protocol":{
            "behaviors":{
                "correct_hold_procedure":{"passed":has_hold,"weight":2},
                "hold_refresh":{"passed":hold_refresh_followed,"weight":2},
                "appropriate_transfer_script":{"passed":has_followed_proper_tranfer,"weight":2},
                "no_dead_air":{"passed":no_dead_air ,"weight":2}
                
            }
        },
        "9. Conversational Ability": {
            "behaviors": {
                "grammatically_correct": {"passed": llm_checks.get('grammatically_correct', False), "weight": 1},
                "simple_phrasing": {"passed": llm_checks.get('simple_phrasing', False), "weight": 1},
                "no_slangs_or_jargons": {"passed": llm_checks.get('no_slangs_or_jargons', False), "weight": 1},
                "confident_and_spontaneous": {"passed": llm_checks.get('confident_and_clearly_able_to_atriculate', False), "weight": 1},
                "was_spontaneous_and_displayed_engagement":{"passed":is_spontaneous_and_high_engagement,"weight":1},
                "displayed_good_pronounciation_skills":{"passed":llm_checks.get('demonstrated_good_pronounciation_skills',False),"weight":1},
                "able_to_phrase_correct_info":{"passed":llm_checks.get('was_able_to_phrase_correctly') ,"weight":1}
            }
        },
        "10. Attention to Details": {
            "behaviors": {
                "aware_of_case_history": {"passed": llm_checks.get('aware_of_case_history', False), "weight": 1.66},
                "did_not_ask_available_info": {"passed":not asked_already_available_info , "weight": 1.66},
                "picks_up_emotional_hints": {"passed": llm_checks.get('picks_up_emotional_hints', False), "weight": 1.66}
            }
        },
        "11. Probing": {
            "behaviors": {
                "relevant_probing": {"passed": llm_checks.get('relevant_probing', False), "weight": 4.0},
                "only_necessary_details": {"passed": llm_checks.get('only_necessary_details', False), "weight": 4.0}
            }
        },
        "12. Provided Complete Info": {
            "behaviors": {
                "addressed_all_queries": {"passed": llm_checks.get('addressed_all_queries', False), "weight": 5.0},
                "provided_tat": {"passed": has_tat, "weight": 5.0}
            }
        },
        "13. System Actions (Tagging/Notes)": {
            "behaviors": {
                "completed_system_actions": {"passed": db_system_actions_passed, "weight": 10.0}
            }
        },
        "14. Closing Accurately": {
            "behaviors": {
                "thanked_patient": {"passed": has_closing_thanks, "weight": 1.67},
                "offered_assistance": {"passed": has_closing_assist, "weight": 1.67},
                "was_clear_while_closing":{"passed":llm_checks.get('clear_closing_etiquette',False),"weight":1.67}
            }
        }
    }


    # 9. FINAL SCORE BUILD
    final_scorecard_object = {}
    total_behavior_score = 0.0

    for attr_name, attr_data in scoring_schema.items():
        attr_earned = 0.0
        attr_max = 0.0
        behavior_breakdown = {}

        for b_name, b_info in attr_data["behaviors"].items():
            earned = b_info["weight"] if b_info["passed"] else 0.0

            attr_earned += earned
            attr_max += b_info["weight"]

            behavior_breakdown[b_name] = {
                "passed": b_info["passed"],
                "earned_points": round(earned, 2),
                "max_points": round(b_info["weight"], 2)
            }

        total_behavior_score += attr_earned

        final_scorecard_object[attr_name] = {
            "attribute_earned_score": round(attr_earned, 2),
            "attribute_max_score": round(attr_max, 2),
            "behaviors": behavior_breakdown
        }

    return final_scorecard_object, total_behavior_score

    
def setup_database():
    client = MongoClient(DATABASE_URL)
    return client


def calculate_scores(data, db_client):
    # Grab the active API key
    
    key_index = 0

    for item in data:
        conversation = item['transcript'].get('conversation', [])
        conversation_text = item['transcript'].get('conversation_text', '')
        llm_checks=item.get('evaluation',{})
        

        conversation_text = "\n".join(
            f"{line['speaker']}: {line['text']}" for line in conversation
        )
        

        
        
        bank_info_score, db_reason = evaluate_bank_info(conversation, db_client)
        db_system_actions_passed = (bank_info_score > 0)
        
       
        
        # 3. Process the Master Scorecard
        detailed_scorecard, total_score = calculate_complete_scorecard( 
            llm_checks=llm_checks,
            db_system_actions_passed=db_system_actions_passed,
            conversation=conversation
        )
        print(detailed_scorecard,total_score,conversation_text)
        # 4. Generate remarks for failed behaviors
        failed_attributes = [
            attr for attr, details in detailed_scorecard.items() 
            if details['attribute_earned_score'] < details['attribute_max_score']
        ]
        failed_str = ", ".join(failed_attributes) if failed_attributes else "Perfect Call"
        item['remark'] = f"Points lost in: {failed_str} | DB Check: {db_reason}"
        print(failed_attributes)
        
        # 5. Store components for your database insertion
        item['behaviour_score'] = str(total_score)
        
        # Extract specific legacy scores safely from the new dict
        opening_score = detailed_scorecard.get("1. Opened Appropriately", {}).get("attribute_earned_score", 0)
        closing_score = detailed_scorecard.get("13. Closing Accurately", {}).get("attribute_earned_score", 0)
        
        item['greeting_score'] = str(opening_score)
        item['end_call_score'] = str(closing_score)
        item['bank_info_score'] = str(bank_info_score) 
        
        # Final nested objects for your dashboard metrics
        item['detailed_scorecard'] = detailed_scorecard
        item['raw_llm_checks'] = llm_checks
        
def insert_call_details(db, call_with_call_id):
    new_count=0
    seen_ids_in_batch = set()
    skipped_count = 0
    
    call_details_collection = db['Call_Details']
    
    print("Adding in Call Details\n")
    documents_to_insert = []
    for item in call_with_call_id:
        bridge_id = item.get('bridgeID')
        
        if not bridge_id:
            continue

        if bridge_id in seen_ids_in_batch:
            skipped_count += 1
            continue

        exists = call_details_collection.find_one({'bridgeID': bridge_id})
        if exists:
            skipped_count += 1
            continue

        seen_ids_in_batch.add(bridge_id)

        document = {
            'bridgeID': bridge_id,
            'hangupcause': item.get('hangupcause'),
            'hanguptime': item.get('hanguptime'),
            'agent': item.get('agent'),
            'anstime': item.get('anstime'),
            'campaign': item.get('campaign'),
            'callType': item.get('Type'),
            'agentchannel': str(item.get('agentchannel')) if item.get('agentchannel') is not None else None,
            'dialNumber': item.get('dialNumber') if item.get('dialNumber') is not None else None,
            'channelID': str(item.get('channelID')) if item.get('channelID') is not None else None,
            'startTime': item.get('startTime'),
            'Caller': item.get('Caller'),
            'adminuser': item.get('adminuser'),
            'Disposition': item.get('Disposition'),
            'playbackstarted': str(item.get('playbackstarted')) if item.get('playbackstarted') is not None else None,
            'playbackstarttime': item.get('playbackstarttime') if item.get('playbackstarttime') is not None else None,
            'isDialed': item.get('isDialed') if item.get('isDialed') is not None else None,
        }
        
        documents_to_insert.append(document)
        new_count += 1
        print(f"added id:{bridge_id}")
    
    if documents_to_insert:
        call_details_collection.insert_many(documents_to_insert)
    
    print(f"Inserted {new_count} new records, skipped {skipped_count} duplicates")

def insert_transcription_records(db, data):
    transcription_collection = db['TranscriptRecord']
    
    print("Adding in Transcription Record")
    documents_to_insert = []
    for item in data:
        document = {
            'caller_Id': item['call_id'],
            'Transcription': item['transcript']['conversation'],
            'transcripted_date': datetime.utcnow(),
            'BankInfoPcnt': item['bank_info_score'],
            'TotalScorePercent': item['behaviour_score'],
            'GreetingPcnt': item['greeting_score'],
            'End_Call_Pcnt': item['end_call_score'],
            'Hold_Time': item.get('hold_time', 0),
            'remark': item['remark'],
            'training_module': "",
            'missing_details': "",
            "detailed_scorecard":item['detailed_scorecard']
        }
        documents_to_insert.append(document)
        print(f"{item['call_id']} Saved to Database.")
    
    if documents_to_insert:
        transcription_collection.insert_many(documents_to_insert)

def main(process_date=None):
    if process_date is None:
        yesterday = datetime.now() - timedelta(days=1)
        process_date = yesterday.strftime('%Y-%m-%d')
    
    print(f"\n{'='*60}")
    print(f"Processing calls for date: {process_date}")
    print(f"{'='*60}\n")
    
    token = get_auth_token()
    call_list = fetch_call_data(token, process_date, process_date)
    call_with_call_id = filter_calls_with_bridge_id(call_list)
    
    print(f"Found {len(call_with_call_id)} calls with bridge IDs")
    
    if len(call_with_call_id) == 0:
        print("No calls found for processing. Exiting.")
        return
    
    downloaded_files = download_audio_files(call_with_call_id, token)
    
    if len(downloaded_files) == 0:
        print("No audio files downloaded. Exiting.")
        return
    
    data = process_audio_files_parallel()
    
    if len(data) == 0:
        print("No files processed successfully. Exiting.")
        return
    
    save_output_json(data)
    
    extract_agent_conversations(data)
    add_conversation_text(data)

    db_client = setup_database()
    calculate_scores(data, db_client)
    
    db = db_client['Auto_Call_Auditor']
    
    insert_call_details(db, call_with_call_id)
    insert_transcription_records(db, data)
    
    print(f"\n{'='*60}")
    print(f"✓ Processing complete!")
    print(f"✓ Total calls found: {len(call_with_call_id)}")
    print(f"✓ Audio files downloaded: {len(downloaded_files)}")
    print(f"✓ Calls processed: {len(data)}")
    print(f"✓ Records saved to database: {len(data)}")
    print(f"{'='*60}\n")

if __name__ == "__main__":

    main()