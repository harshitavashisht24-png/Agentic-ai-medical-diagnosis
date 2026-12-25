
# English symptom pools for dataset generation

POOLS = {
    "common_cold": {
        "distinct": [
            "runny nose",
            "sneezing",
            "nasal congestion",
            "sore throat",
            "watery eyes",
        ],
        "core": [
            "mild cough",
            "headache",
            "tiredness",
            "low fever",
        ],
        "ctx": [
            "I have been around someone with a cold.",
            "My nose is blocked, especially at night.",
            "I have difficulty breathing through my nose.",
        ],
    },

    "dengue": {
        "distinct": [
            "pain behind the eyes",
            "skin rash",
            "severe joint pain",
            "muscle pain",
            "red spots on skin",
        ],
        "core": [
            "high fever",
            "headache",
            "body pain",
            "nausea",
        ],
        "ctx": [
            "I live in an area where mosquitoes are common.",
            "I have recently been bitten by mosquitoes.",
            "I feel extremely tired and weak.",
        ],
    },

    "influenza": {
        "distinct": [
            "sore throat",
            "dry cough",
            "chills",
            "muscle aches",
            "runny nose",
        ],
        "core": [
            "fever",
            "headache",
            "body pain",
            "tiredness",
        ],
        "ctx": [
            "The symptoms started suddenly.",
            "I have been feeling very weak.",
            "Someone around me recently had the flu.",
        ],
    },

    "malaria": {
        "distinct": [
            "shaking chills",
            "excessive sweating",
            "recurrent fever",
            "alternating chills and fever",
            "enlarged spleen",
        ],
        "core": [
            "fever",
            "headache",
            "weakness",
            "nausea",
        ],
        "ctx": [
            "I recently travelled to a malaria-prone area.",
            "I have experienced repeated episodes of fever.",
            "I have been exposed to mosquito bites.",
        ],
    },

    "typhoid": {
        "distinct": [
            "abdominal pain",
            "loss of appetite",
            "diarrhea",
            "constipation",
            "persistent fever",
        ],
        "core": [
            "fever",
            "headache",
            "weakness",
            "body pain",
        ],
        "ctx": [
            "I recently consumed food or water outside.",
            "I have stomach discomfort and digestive problems.",
            "My fever has been increasing gradually.",
        ],
    },

    "pneumonia": {
        "distinct": [
            "chest pain while breathing",
            "shortness of breath",
            "cough with phlegm",
            "rapid breathing",
            "chest discomfort",
        ],
        "core": [
            "fever",
            "cough",
            "tiredness",
            "weakness",
        ],
        "ctx": [
            "I have been coughing continuously.",
            "I feel discomfort when taking deep breaths.",
            "My cough is producing mucus.",
        ],
    },

    "asthma": {
        "distinct": [
            "wheezing",
            "chest tightness",
            "breathlessness",
            "difficulty breathing at night",
            "breathing difficulty after exercise",
        ],
        "core": [
            "cough",
            "chest discomfort",
            "shortness of breath",
        ],
        "ctx": [
            "My symptoms become worse around dust.",
            "I experience breathing problems at night.",
            "My breathing becomes difficult after exercise.",
        ],
    },

    "migraine": {
        "distinct": [
            "one-sided throbbing headache",
            "sensitivity to light",
            "sensitivity to sound",
            "visual disturbances",
            "throbbing head pain",
        ],
        "core": [
            "headache",
            "nausea",
            "vomiting",
            "dizziness",
        ],
        "ctx": [
            "Bright lights make my headache worse.",
            "I need to rest in a dark and quiet room.",
            "My headache becomes worse with physical activity.",
        ],
    },
}


# Hinglish symptom dictionary
# Keys must match symptom names used in HINGLISH_POOLS.

HINGLISH = {
    # Common cold
    "runny nose": "naak behna",
    "sneezing": "chheenk aana",
    "nasal congestion": "naak band hona",
    "sore throat": "gale mein dard",
    "watery eyes": "aankhon se paani aana",
    "mild cough": "halki khansi",
    "headache": "sir dard",
    "tiredness": "thakaan",
    "low fever": "halka bukhar",

    # Dengue
    "pain behind the eyes": "aankhon ke peeche dard",
    "skin rash": "skin par daane",
    "severe joint pain": "jodon mein tez dard",
    "muscle pain": "maanspeshiyon mein dard",
    "red spots on skin": "skin par laal nishaan",
    "high fever": "tez bukhar",
    "body pain": "shareer mein dard",
    "nausea": "ulti jaisa lagna",

    # Influenza
    "dry cough": "sookhi khansi",
    "chills": "thand lagna",
    "muscle aches": "maanspeshiyon mein dard",
    "fever": "bukhar",
    "weakness": "kamzori",

    # Malaria
    "shaking chills": "zor se thand lagna",
    "excessive sweating": "bahut paseena aana",
    "recurrent fever": "baar baar bukhar aana",
    "alternating chills and fever": "kabhi thand kabhi bukhar",
    "enlarged spleen": "tilli badhna",

    # Typhoid
    "abdominal pain": "pet mein dard",
    "loss of appetite": "bhookh na lagna",
    "diarrhea": "dast lagna",
    "constipation": "kabz hona",
    "persistent fever": "lagataar bukhar",

    # Pneumonia
    "chest pain while breathing": "saans lete waqt seene mein dard",
    "shortness of breath": "saans lene mein dikkat",
    "cough with phlegm": "balgam wali khansi",
    "rapid breathing": "tez saans chalna",
    "chest discomfort": "seene mein pareshani",
    "cough": "khansi",

    # Asthma
    "wheezing": "saans lete waqt seeti ki awaaz",
    "chest tightness": "seene mein jakadna",
    "breathlessness": "saans phoolna",
    "difficulty breathing at night": "raat ko saans lene mein dikkat",
    "breathing difficulty after exercise": "exercise ke baad saans lene mein dikkat",

    # Migraine
    "one-sided throbbing headache": "sir ke ek taraf tez dard",
    "sensitivity to light": "roshni se dikkat",
    "sensitivity to sound": "awaaz se dikkat",
    "visual disturbances": "aankhon ke saamne dhundhla dikhna",
    "throbbing head pain": "sir mein dhadakne jaisa dard",
    "vomiting": "ulti hona",
    "dizziness": "chakkar aana",
}


# Hinglish symptom pools for each disease

HINGLISH_POOLS = {
    "common_cold": [
        "runny nose",
        "sneezing",
        "nasal congestion",
        "sore throat",
        "watery eyes",
        "mild cough",
        "headache",
        "tiredness",
    ],

    "dengue": [
        "pain behind the eyes",
        "skin rash",
        "severe joint pain",
        "muscle pain",
        "high fever",
        "body pain",
        "nausea",
    ],

    "influenza": [
        "sore throat",
        "dry cough",
        "chills",
        "muscle aches",
        "runny nose",
        "fever",
        "headache",
        "weakness",
    ],

    "malaria": [
        "shaking chills",
        "excessive sweating",
        "recurrent fever",
        "alternating chills and fever",
        "headache",
        "weakness",
        "nausea",
    ],

    "typhoid": [
        "abdominal pain",
        "loss of appetite",
        "diarrhea",
        "constipation",
        "persistent fever",
        "headache",
        "weakness",
    ],

    "pneumonia": [
        "chest pain while breathing",
        "shortness of breath",
        "cough with phlegm",
        "rapid breathing",
        "fever",
        "cough",
        "weakness",
    ],

    "asthma": [
        "wheezing",
        "chest tightness",
        "breathlessness",
        "difficulty breathing at night",
        "breathing difficulty after exercise",
        "cough",
    ],

    "migraine": [
        "one-sided throbbing headache",
        "sensitivity to light",
        "sensitivity to sound",
        "visual disturbances",
        "throbbing head pain",
        "nausea",
        "vomiting",
        "dizziness",
    ],
}
