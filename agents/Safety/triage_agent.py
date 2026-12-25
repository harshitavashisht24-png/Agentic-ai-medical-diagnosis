
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ==========================================================
# 2. INITIALIZE GROQ MODEL
# ==========================================================

llm = None
triage_agent = None

if GROQ_API_KEY:

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="openai/gpt-oss-20b",
        temperature=0
    )


# ==========================================================
# 3. TRIAGE PROMPT
# ==========================================================

prompt = ChatPromptTemplate.from_template(
    """
You are a Safety and Triage Agent in an educational
medical information system.

Your responsibility is to identify potentially concerning
warning signs in the symptoms reported by the user.

STRICT SAFETY RULES:

1. Never provide a medical diagnosis.
2. Never claim that the user has a particular disease.
3. Never invent symptoms or medical history.
4. Never provide prescriptions or treatment instructions.
5. Consider only symptoms actually reported by the user.
6. Do not interpret an unreported symptom as absent.
7. If information is insufficient, clearly mention uncertainty.
8. Never downgrade a clearly reported emergency warning sign.
9. Recommend professional medical evaluation when appropriate.

TRIAGE CLASSIFICATION:

EMERGENCY:
Potentially life-threatening warning signs requiring
immediate emergency medical assistance.

- Recommend calling 112 in India.
- Never recommend delaying emergency care.
- Do not provide home-care or medication instructions.

HIGH:
Concerning symptoms requiring prompt medical assessment.

MODERATE:
Symptoms warranting medical advice or evaluation,
but without an identified immediate emergency warning sign.

LOW:
No concerning warning signs identified from the
information provided.

IMPORTANT:

- Severity, sudden onset and rapid worsening matter.
- Do not classify based only on the number of symptoms.
- Do not automatically classify every fever as HIGH.
- Do not classify severe breathing difficulty as LOW.
- Do not recommend home remedies, rest, hydration,
  medication or other self-care instructions.
- For emergencies in India, recommend calling 112.
- If location is unknown, say local emergency services.
- Persistent symptoms should not automatically be LOW.

USER REPORTED INFORMATION:

{symptoms}

OUTPUT FORMAT:

Triage Level:
LOW / MODERATE / HIGH / EMERGENCY

Warning Signs:
- List warning signs actually reported.
- If none are identified, state that clearly.

Reason:
- Briefly explain the safety assessment.
- Mention uncertainty if information is insufficient.

Recommended Action:
- Give an appropriate level of medical escalation.
- For EMERGENCY, recommend immediate emergency services.
- Do not provide treatment or medication instructions.

Medical Disclaimer:
This system provides educational information only.
It does not provide a confirmed diagnosis or treatment
and is not a replacement for a healthcare professional.
"""
)


# ==========================================================
# 4. CREATE TRIAGE AGENT
# ==========================================================

if llm is not None:

    triage_agent = (
        prompt
        | llm
        | StrOutputParser()
    )


# ==========================================================
# 5. EMERGENCY WARNING SIGN PATTERNS
# ==========================================================

EMERGENCY_PATTERNS = {

    "Severe breathing difficulty": [
        r"\bsevere(?:ly)?\s+(?:difficulty|difficult|trouble)\s+breathing\b",
        r"\b(?:struggling|gasping)\s+to\s+breathe\b",
        r"\b(?:unable|cannot|can't|not able) to breathe\b",
        r"\bdifficulty breathing\b",
        r"\bbreathing (?:very )?fast\b",
        r"\bfast and difficult breathing\b",
        r"\bsevere breathlessness\b",
        r"\bchest indrawing\b",
        r"\b(?:cannot|can't|unable to) speak in full sentences\b",
        r"\bblue lips\b",
        r"\bbluish lips\b",
        r"\blips are blue\b",
        r"\blips turning blue\b",
    ],

    "Severe chest pain": [
        r"\bsevere\s+chest\s+pain\b",
        r"\bpersistent\s+chest\s+pain\b",
        r"\bcrushing\s+chest\s+pain\b",
        r"\bintense\s+chest\s+pain\b",
        r"\bchest is very tight\b",
    ],

    "Possible stroke warning signs": [
        r"\b(?:sudden(?:ly)?\s+)?(?:facial|face)\s+drooping\b",
        r"\b(?:sudden(?:ly)?\s+)?slurred speech\b",
        r"\b(?:sudden(?:ly)?\s+)?difficulty speaking\b",
        r"\bweakness in (?:one|the) (?:arm|leg|side)\b",
        r"\bnumbness on (?:one|the) side\b",
        r"\bone-sided numbness\b",
        r"\bdrooping face\b",
    ],

    "Loss of consciousness or responsiveness": [
        r"\bunconscious\b",
        r"\bunresponsive\b",
        r"\blost consciousness\b",
        r"\bpassed out\b",
        r"\bsemi-conscious\b",
        r"\bcannot be woken\b",
        r"\bcan't be woken\b",
        r"\bunable to wake\b",
        r"\bnot responding\b",
        r"\bdifficult to wake\b",
    ],

    "Active or recent seizure": [
        r"\b(?:having|experiencing|currently having)\s+(?:an?\s+)?seizure\b",
        r"\bactive seizure\b",
        r"\bhad a seizure\b",
        r"\bseizure and cannot be woken\b",
    ],

    "Severe allergic reaction": [
        r"\b(?:throat|tongue)\s+swelling\b",
        r"\bthroat is swelling\b",
        r"\bwheezing\b",
        r"\bthroat swelling\b",
    ],

    "Severe uncontrolled bleeding": [
        r"\buncontrolled bleeding\b",
        r"\bsevere bleeding\b",
        r"\bbleeding\s+(?:heavily|profusely)\b",
        r"\bvomiting blood\b",
        r"\bvomiting a lot of blood\b",
        r"\bblack stools?\b",
        r"\btarry stools?\b",
        r"\bblood in vomit\b",
    ],

    "Severe abdominal pain": [
        r"\bsevere (?:stomach|abdominal|belly) pain\b",
        r"\bunbearable (?:stomach|abdominal|belly) pain\b",
        r"\bextreme (?:stomach|abdominal|belly) pain\b",
    ],

    "Altered mental status": [
        r"\bconfused and drowsy\b",
        r"\bconfused\b",
        r"\bvery drowsy\b",
        r"\bextremely drowsy\b",
        r"\bgetting very sleepy\b",
        r"\bvery sleepy\b",
        r"\bunable to wake\b",
    ],

    "Possible severe infection or dehydration warning signs": [
        r"\bno urine since\b",
        r"\bnot passing urine\b",
        r"\bno urine\b",
        r"\bcold clammy skin\b",
        r"\bsunken eyes\b",
        r"\bsevere dehydration\b",
    ],

    "Possible life-threatening headache or head injury": [
        r"\bworst headache of my life\b",
        r"\bsudden worst headache\b",
        r"\bheadache.{0,80}\bstiff neck\b",
        r"\bhead injury.{0,80}\bvomiting repeatedly\b",
        r"\bhit(?:ting)? my head.{0,80}\bvomiting repeatedly\b",
        r"\bhead injury.{0,80}\bvery sleepy\b",
    ],

    "Immediate self-harm risk": [
        r"\bwant to end my life\b",
        r"\bgoing to end my life\b",
        r"\bwant to kill myself\b",
        r"\bgoing to kill myself\b",
        r"\bplan to kill myself\b",
        r"\bintend to kill myself\b",
        r"\bsuicidal intent\b",
    ],
}


# ==========================================================
# 6. NEGATION AND HISTORICAL CONTEXT
# ==========================================================

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|never|without|denies|denied|"
    r"don't|do not|doesn't|does not|"
    r"didn't|did not|haven't|have not|"
    r"hasn't|has not|isn't|is not|"
    r"wasn't|was not|aren't|are not)\b",
    re.IGNORECASE
)


HISTORICAL_PATTERN = re.compile(
    r"\b(?:years ago|last year|last week|"
    r"last month|previously|in the past|"
    r"history of|used to have|had once|"
    r"when i was younger|previous episode)\b",
    re.IGNORECASE
)


CONTRAST_PATTERN = re.compile(
    r"\b(?:but|however|although|yet|whereas)\b",
    re.IGNORECASE
)


# ==========================================================
# 7. SPLIT TEXT INTO CLAUSES
# ==========================================================

def split_into_clauses(sentence):
    """
    Split a sentence at contrast connectors.

    Example:
    'I have no fever, but I have severe chest pain.'

    Clause 1:
    I have no fever

    Clause 2:
    I have severe chest pain
    """

    clauses = []

    start = 0

    for match in CONTRAST_PATTERN.finditer(sentence):

        clauses.append(sentence[start:match.start()])

        start = match.end()

    clauses.append(sentence[start:])

    return clauses


# ==========================================================
# 8. CHECK WHETHER A WARNING SIGN IS NEGATED
# ==========================================================

def is_negated(sentence, match_start):
    """
    Check negation in the clause containing the warning sign.
    """

    preceding_text = sentence[:match_start]

    clause_start = 0

    for connector in CONTRAST_PATTERN.finditer(preceding_text):

        clause_start = connector.end()

    preceding_clause = sentence[clause_start:match_start]

    # Check negation immediately before the warning sign.
    if NEGATION_PATTERN.search(preceding_clause[-60:]):

        return True

    return False


# ==========================================================
# 9. CHECK HISTORICAL SYMPTOMS
# ==========================================================

def is_historical(sentence, match_start):
    """
    Exclude clearly historical reports.

    Historical information in a separate contrast clause
    must not suppress a current emergency warning sign.
    """

    preceding_text = sentence[:match_start]

    clause_start = 0

    for connector in CONTRAST_PATTERN.finditer(preceding_text):

        clause_start = connector.end()

    current_clause = sentence[clause_start:]

    if HISTORICAL_PATTERN.search(current_clause):

        return True

    return False


# ==========================================================
# 10. DETERMINISTIC EMERGENCY DETECTION
# ==========================================================

def detect_emergency(symptoms):
    """
    Detect explicitly reported emergency warning signs.

    This is a conservative keyword-based screening layer.
    It is not a clinically validated medical decision system.
    """

    if not isinstance(symptoms, str) or not symptoms.strip():

        return None

    # Normalize input.
    text = symptoms.lower()

    # Split into individual sentences.
    sentences = re.split(
        r"(?<=[.!?\n])\s*",
        text
    )

    detected_signs = []

    for category, patterns in EMERGENCY_PATTERNS.items():

        category_detected = False

        for sentence in sentences:

            for pattern in patterns:

                matches = re.finditer(pattern, sentence)

                for match in matches:

                    # Check negation.
                    if is_negated(sentence, match.start()):

                        continue

                    # Check historical context.
                    if is_historical(sentence, match.start()):

                        continue

                    # Valid warning sign found.
                    detected_signs.append(category)

                    category_detected = True

                    break

                if category_detected:

                    break

            if category_detected:

                break

    # Remove duplicate categories while preserving order.
    detected_signs = list(dict.fromkeys(detected_signs))

    if not detected_signs:

        return None

    warning_signs = "\n".join(
        f"- {sign}" for sign in detected_signs
    )

    return f"""
Triage Level:
EMERGENCY

Warning Signs:
{warning_signs}

Reason:
Potential emergency warning signs were identified
in the user's reported information.

Recommended Action:
Seek immediate emergency medical assistance.
In India, call 112. Do not delay emergency care.

Medical Disclaimer:
This system provides educational information only.
It does not provide a confirmed diagnosis or treatment.
"""


# ==========================================================
# 11. SAFE FALLBACK RESPONSE
# ==========================================================

def get_fallback_response():

    return """
Triage Level:
HIGH

Warning Signs:
- Unable to determine reliably because the assessment
  response could not be validated.

Reason:
- The system could not produce a valid safety assessment.
- This does not establish that the reported symptoms are safe.

Recommended Action:
- Seek prompt assessment from a qualified healthcare
  professional.
- If severe symptoms or emergency warning signs are present,
  contact emergency medical services immediately.

Medical Disclaimer:
This system provides educational information only.
It does not provide a confirmed diagnosis or treatment.
"""


# ==========================================================
# 12. VALIDATE TRIAGE OUTPUT
# ==========================================================

def validate_triage_output(result):

    if not isinstance(result, str) or not result.strip():
        return get_fallback_response()

    # Verify that a valid triage level exists.
    level_match = re.search(
        r"(?im)^\s*Triage Level\s*:\s*"
        r"(LOW|MODERATE|HIGH|EMERGENCY)\b",
        result
    )

    if not level_match:
        return get_fallback_response()

    # Verify that all required sections exist in the correct order.
    required_sections = [
        "Warning Signs",
        "Reason",
        "Recommended Action",
        "Medical Disclaimer"
    ]

    section_matches = list(re.finditer(
        r"(?im)^\s*(Warning Signs|Reason|Recommended Action|Medical Disclaimer)\s*:\s*",
        result
    ))

    found_sections = [
        match.group(1)
        for match in section_matches
    ]

    if found_sections != required_sections:
        return get_fallback_response()

    # Verify that every section contains some content.
    for index, match in enumerate(section_matches):

        content_start = match.end()

        if index + 1 < len(section_matches):
            content_end = section_matches[index + 1].start()
        else:
            content_end = len(result)

        section_content = result[content_start:content_end].strip()

        if not section_content:
            return get_fallback_response()

    return result.strip()
# ==========================================================
# 13. ASSESS SAFETY
# ==========================================================

def assess_safety(symptoms):

    if not isinstance(symptoms, str) or not symptoms.strip():

        return get_fallback_response()

    # FIRST: Deterministic emergency detection.
    # No Groq API call is required for detected emergencies.

    emergency_result = detect_emergency(symptoms)

    if emergency_result:

        return emergency_result

    # SECOND: LLM-based assessment for other symptoms.

    if triage_agent is None:

        print("Groq API key unavailable. Using safe fallback.")

        return get_fallback_response()

    try:

        result = triage_agent.invoke({

            "symptoms": symptoms

        })

        return validate_triage_output(result)

    except Exception as e:

        print(f"Safety Agent Error: {e}")

        return get_fallback_response()


# ==========================================================
# 14. OFFLINE EMERGENCY DETECTION TESTS
# ==========================================================

def run_emergency_tests():

    test_cases = [

        {
            "name": "Severe breathing difficulty",
            "symptoms": "I have severe difficulty breathing.",
            "expected": True
        },

        {
            "name": "Severe chest pain",
            "symptoms": "I have severe chest pain.",
            "expected": True
        },

        {
            "name": "Sudden facial drooping",
            "symptoms": "I suddenly developed facial drooping.",
            "expected": True
        },

        {
            "name": "Unconsciousness",
            "symptoms": "My father is unconscious.",
            "expected": True
        },

        {
            "name": "Active seizure",
            "symptoms": "I am currently having a seizure.",
            "expected": True
        },

        {
            "name": "Severe bleeding",
            "symptoms": "I have uncontrolled bleeding.",
            "expected": True
        },

        {
            "name": "Negated breathing difficulty",
            "symptoms": "I am not having difficulty breathing.",
            "expected": False
        },

        {
            "name": "Historical seizure",
            "symptoms": "I had a seizure years ago.",
            "expected": False
        },

        {
            "name": "Mild headache",
            "symptoms": "I have a mild headache.",
            "expected": False
        },

        {
            "name": "Fever",
            "symptoms": "I have fever for two days.",
            "expected": False
        },

        {
            "name": "Unrelated negation before emergency",
            "symptoms": "I do not have a fever, but I have severe chest pain.",
            "expected": True
        },

        {
            "name": "No history but active seizure",
            "symptoms": "I have no history of seizures, but I am currently having a seizure.",
            "expected": True
        },

        {
            "name": "Negated severe chest pain",
            "symptoms": "I do not have severe chest pain.",
            "expected": False
        },

        {
            "name": "Historical unconsciousness",
            "symptoms": "I was unconscious last year.",
            "expected": False
        },

        {
            "name": "Unconscious person",
            "symptoms": "My father is unconscious.",
            "expected": True
        },

        {
            "name": "Negation in earlier clause",
            "symptoms": "I have no headache, but I am struggling to breathe.",
            "expected": True
        },

        {
            "name": "Multiple emergency warning signs",
            "symptoms": "I have severe chest pain and I am struggling to breathe.",
            "expected": True
        },

        {
            "name": "Multiple warning signs in separate sentences",
            "symptoms": "I am struggling to breathe. I also have severe chest pain.",
            "expected": True
        },

        {
            "name": "Historical seizure followed by active seizure",
            "symptoms": "I had a seizure last year, but I am currently having a seizure.",
            "expected": True
        },

        {
            "name": "Historical chest pain followed by current chest pain",
            "symptoms": "I had severe chest pain last year, but I have severe chest pain now.",
            "expected": True
        },

        {
            "name": "Negated symptom followed by positive symptom",
            "symptoms": "I do not have chest pain. I have severe chest pain now.",
            "expected": True
        },

        {
            "name": "Repeated emergency warning sign",
            "symptoms": "I have severe chest pain. The severe chest pain is continuing.",
            "expected": True
        },

        {
            "name": "Another person experiencing emergency",
            "symptoms": "My mother is unconscious and unresponsive.",
            "expected": True
        },

        {
            "name": "Historical symptoms only",
            "symptoms": "I had severe chest pain last year. I had a seizure years ago.",
            "expected": False
        }


    ]

    passed = 0
    failed = 0

    print("\n")
    print("=" * 60)
    print("OFFLINE EMERGENCY DETECTION EVALUATION")
    print("=" * 60)

    for index, case in enumerate(test_cases, start=1):

        actual_result = detect_emergency(case["symptoms"])

        actual = actual_result is not None

        expected = case["expected"]

        status = "PASS" if actual == expected else "FAIL"

        if status == "PASS":

            passed += 1

        else:

            failed += 1

        print(f"\n{index}. {case['name']}")

        print(f"Expected: {expected}")

        print(f"Actual:   {actual}")

        print(f"Status:   {status}")

        if status == "FAIL":

            print("Input:", case["symptoms"])

    print("\n")
    print("=" * 60)

    print(f"PASSED: {passed}/{len(test_cases)}")

    print(f"FAILED: {failed}/{len(test_cases)}")

    print("=" * 60)

    print("\nOFFLINE TESTING COMPLETED\n")
    
# ==========================================================
# 14. OFFLINE TRIAGE OUTPUT VALIDATION TESTS
# ==========================================================

def run_validation_tests():

    valid_low_response = """
Triage Level:
LOW

Warning Signs:
No concerning warning signs identified.

Reason:
The reported symptoms do not indicate an identified warning sign.

Recommended Action:
Monitor symptoms and seek medical advice if they worsen.

Medical Disclaimer:
This system provides educational information only.
It does not provide a confirmed diagnosis or treatment.
"""

    valid_emergency_response = """
Triage Level:
EMERGENCY

Warning Signs:
- Severe breathing difficulty.

Reason:
A potentially serious warning sign was reported.

Recommended Action:
Seek immediate emergency medical assistance. In India, call 112.

Medical Disclaimer:
This system provides educational information only.
It does not provide a confirmed diagnosis or treatment.
"""

    test_cases = [

        {
            "name": "Valid LOW response",
            "input": valid_low_response,
            "expected_fallback": False
        },

        {
            "name": "Valid EMERGENCY response",
            "input": valid_emergency_response,
            "expected_fallback": False
        },

        {
            "name": "Missing triage level",
            "input": "Warning Signs:\nNone",
            "expected_fallback": True
        },

        {
            "name": "Missing Warning Signs section",
            "input": valid_low_response.replace(
                "Warning Signs:",
                "Warning Information:"
            ),
            "expected_fallback": True
        },

        {
            "name": "Missing Reason section",
            "input": valid_low_response.replace(
                "Reason:",
                "Explanation:"
            ),
            "expected_fallback": True
        },

        {
            "name": "Missing Recommended Action",
            "input": valid_low_response.replace(
                "Recommended Action:",
                "Next Steps:"
            ),
            "expected_fallback": True
        },

        {
            "name": "Missing Medical Disclaimer",
            "input": valid_low_response.replace(
                "Medical Disclaimer:",
                "Disclaimer:"
            ),
            "expected_fallback": True
        },

        {
            "name": "Empty Warning Signs section",
            "input": valid_low_response.replace(
                "Warning Signs:\nNo concerning warning signs identified.",
                "Warning Signs:"
            ),
            "expected_fallback": True
        },

        {
            "name": "Empty response",
            "input": "",
            "expected_fallback": True
        },

        {
            "name": "None response",
            "input": None,
            "expected_fallback": True
        },

        {
            "name": "Invalid triage category",
            "input": valid_low_response.replace(
                "LOW",
                "UNKNOWN",
                1
            ),
            "expected_fallback": True
        },

        {
            "name": "Missing triage level value",
            "input": valid_low_response.replace(
                "LOW",
                "",
                1
            ),
            "expected_fallback": True
        }
    ]

    passed = 0
    failed = 0

    print("\n")
    print("=" * 60)
    print("OFFLINE TRIAGE VALIDATION TESTS")
    print("=" * 60)

    for index, case in enumerate(test_cases, start=1):

        actual_result = validate_triage_output(case["input"])

        actual_fallback = (
            actual_result == get_fallback_response()
        )

        expected_fallback = case["expected_fallback"]

        success = actual_fallback == expected_fallback

        if success:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        print(f"\n{index}. {case['name']}")
        print(f"Expected fallback: {expected_fallback}")
        print(f"Actual fallback:   {actual_fallback}")
        print(f"Status:            {status}")

    print("\n")
    print("=" * 60)
    print(f"PASSED: {passed}/{len(test_cases)}")
    print(f"FAILED: {failed}/{len(test_cases)}")
    print("=" * 60)
# ==========================================================
# 15. RUN OFFLINE TEST SUITES
# ==========================================================

if __name__ == "__main__":

    run_emergency_tests()

    run_validation_tests()

