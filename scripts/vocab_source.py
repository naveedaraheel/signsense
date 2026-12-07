"""Hand-drafted candidate vocabulary for SignSense (DRAFT: needs WLASL verification).

Each group: (category, scenarios, space-separated glosses).
Glosses are UPPERCASE; underscores join multi-word signs (THANK_YOU).
'general' words are available in every scenario; clinic/bank words only in theirs.
A word listed in several groups gets the union of their scenarios.
"""
ALL = ["general", "clinic", "bank"]

# Removed after checking the Hugging Face copy (8 Dec 2026): CHOOSE has no videos there (all 8 are absent).
GROUPS: list[tuple[str, list[str], str]] = [
    ("question_pronoun", ALL, "ME YOU WE THEY HE_SHE MY YOUR WHO WHAT WHERE WHEN WHY HOW WHICH"),
    ("social", ALL, "HELLO GOODBYE THANK_YOU PLEASE SORRY WELCOME YES NO MAYBE HELP NAME NICE MEET GOOD BAD FINE CAN"),
    ("people", ALL, "MAN WOMAN CHILD BABY FAMILY MOTHER FATHER SISTER BROTHER FRIEND PERSON HUSBAND WIFE SON DAUGHTER DEAF HEARING INTERPRETER"),
    ("verb", ALL, "WANT NEED HAVE GO COME GIVE TAKE KNOW UNDERSTAND THINK FEEL LIKE LOVE SEE LOOK HEAR SAY TELL ASK ANSWER WAIT STOP START FINISH WORK LEARN EAT DRINK SLEEP SIT STAND WALK WRITE READ SIGN TALK CALL BUY USE TRY FORGET REMEMBER REPEAT SHOW CHANGE OPEN CLOSE LIVE MOVE"),
    ("descriptor", ALL, "BIG SMALL HOT COLD NEW OLD SAME DIFFERENT EASY HARD FAST SLOW HAPPY SAD ANGRY TIRED SCARED WORRIED SURE READY BUSY SICK WELL HUNGRY THIRSTY MORE ENOUGH ALL SOME NONE VERY LITTLE MUCH"),
    ("time", ALL, "NOW TODAY TOMORROW YESTERDAY MORNING AFTERNOON NIGHT WEEK MONTH YEAR TIME LATER BEFORE AFTER ALWAYS NEVER MINUTE HOUR DAY MONDAY TUESDAY WEDNESDAY THURSDAY FRIDAY SATURDAY SUNDAY"),
    ("number", ALL, "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN HUNDRED THOUSAND"),
    ("place_thing", ALL, "HOME SCHOOL STORE RESTROOM STREET CAR BUS HERE THERE WATER FOOD MILK LEFT RIGHT UP DOWN PHONE COMPUTER PAPER"),
    ("body", ["clinic"], "HEAD EYE EAR NOSE MOUTH TOOTH THROAT NECK SHOULDER ARM HAND FINGER CHEST HEART STOMACH BACK LEG KNEE FOOT SKIN BLOOD BONE"),
    ("symptom", ["clinic"], "PAIN FEVER COUGH SNEEZE VOMIT DIZZY ALLERGY RASH BLEED BREATHE FAINT INFECTION BROKEN BURN CUT WEAK ITCH SWELL HURT"),
    ("medical", ["clinic"], "DOCTOR NURSE HOSPITAL CLINIC PHARMACY MEDICINE PILL SHOT APPOINTMENT EMERGENCY AMBULANCE INSURANCE TEST SURGERY PREGNANT DIABETES DIET EXERCISE REST CHECK SWALLOW EXPLAIN WORSE BETTER"),
    ("banking", ["bank"], "BANK MONEY ACCOUNT CARD CREDIT LOAN INTEREST SAVE DEPOSIT WITHDRAW TRANSFER CASH DOLLAR PAY SELL PRICE COST FEE BALANCE FORM ID NUMBER ADDRESS PASSWORD MANAGER LINE SAFE LOST STOLEN RENT HOUSE BILL FREE EXPENSIVE CHEAP CHECK APPLY CANCEL PROBLEM MISTAKE CORRECT BUSINESS INCOME JOB DOCUMENT"),
]

# English words/phrases that map to a gloss but are not simply the lowercase gloss.
SYNONYMS: dict[str, list[str]] = {
    "i": ["ME"], "im": ["ME"], "mine": ["MY"], "he": ["HE_SHE"], "she": ["HE_SHE"],
    "his": ["HE_SHE"], "her": ["HE_SHE"], "thanks": ["THANK_YOU"], "thank you": ["THANK_YOU"],
    "hi": ["HELLO"], "bye": ["GOODBYE"], "okay": ["FINE"], "ok": ["FINE"],
    "not": ["NO"], "dont": ["NO"], "cant": ["CAN", "NO"], "hurts": ["PAIN"], "ache": ["PAIN"],
    "headache": ["HEAD", "PAIN"], "stomachache": ["STOMACH", "PAIN"], "backache": ["BACK", "PAIN"],
    "bathroom": ["RESTROOM"], "toilet": ["RESTROOM"], "mom": ["MOTHER"], "mum": ["MOTHER"],
    "dad": ["FATHER"], "kid": ["CHILD"], "kids": ["CHILD"], "children": ["CHILD"],
    "sick": ["SICK"], "ill": ["SICK"], "dizzy": ["DIZZY"], "throw up": ["VOMIT"],
    "medication": ["MEDICINE"], "drugs": ["MEDICINE"], "injection": ["SHOT"],
    "ambulance": ["AMBULANCE"], "cash": ["CASH"], "cheque": ["CHECK"], "dollars": ["DOLLAR"],
    "withdrawal": ["WITHDRAW"], "pin": ["PASSWORD"], "mr": [], "mrs": [],
    "interpreter": ["INTERPRETER"], "deaf": ["DEAF"], "again": ["REPEAT"],
    "how much": ["HOW", "MUCH"], "how are you": ["HOW", "YOU"],
}

# Function words with no sign in ASL gloss order; dropped by englishToGloss.
DROPPED_WORDS = ["a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "to",
                 "of", "do", "does", "did", "will", "would", "it", "that", "this", "and", "for", "with", "at", "in", "on"]

# Our gloss -> the gloss WLASL uses for the same sign (checked by looking the words up in
# WLASL_v0.3.json). Only add an entry after watching a WLASL clip to confirm it is the same sign
# (an English word can have several ASL signs, e.g. "broke" means "no money", not "broken").
WLASL_ALIASES: dict[str, str] = {
    "HE_SHE": "she",      # ASL uses one pointing sign for he and she
    "WORRIED": "worry",
    "LOST": "lose",
    "STOLEN": "steal",
}
