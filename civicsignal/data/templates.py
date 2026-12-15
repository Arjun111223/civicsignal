# -*- coding: utf-8 -*-
"""Complaint phrasing banks for English, Hindi and Marathi.

Realistic evaluation of CivicSignal needs complaints that describe *the same
underlying problem in wildly different words and scripts*.  A complaint is
assembled from independent pools so that two reports of one problem rarely share
surface form:

    [duration clause] + core sentence + [recurrence clause]
                      + [no-action clause] + [impact clause] + [urgency clause]

Only the core sentence is category-specific; everything else varies freely,
which is exactly the nuisance variation a production intake channel produces.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

Lang = str

# --------------------------------------------------------------------------- #
# Core sentences per category and language.  {place} is a landmark phrase,
# {locality} the neighbourhood name.
# --------------------------------------------------------------------------- #

TEMPLATES: Dict[str, Dict[Lang, List[str]]] = {
    "garbage_collection": {
        "en": [
            "Garbage has not been collected {place} in {locality}.",
            "The waste bin {place} is overflowing and nobody comes to empty it, {locality}.",
            "No ghanta gaadi has come to our lane {place}, {locality}; trash is piling on the footpath.",
            "Rubbish is lying scattered {place} in {locality} and the sweeper has stopped coming.",
            "Dry and wet waste is dumped together {place}, {locality}, and the heap keeps growing.",
        ],
        "hi": [
            "{locality} में {place} कचरा नहीं उठाया गया है।",
            "{locality} में {place} कूड़े का ढेर लगा हुआ है, कोई सफाई कर्मचारी नहीं आता।",
            "हमारी गली में {place} घंटा गाड़ी नहीं आती, {locality}, कचरा सड़क पर फैला है।",
            "{place} कचरा पेटी भर गई है और बदबू फैल रही है, {locality}।",
            "{locality} में {place} गीला और सूखा कचरा एक साथ पड़ा है।",
        ],
        "mr": [
            "{locality} मध्ये {place} कचरा उचलला नाही.",
            "{place} कचराकुंडी भरून ओसंडून वाहत आहे, {locality}, कोणीही उचलायला येत नाही.",
            "आमच्या गल्लीत {place} घंटागाडी येत नाही, {locality}; कचऱ्याचा ढीग वाढतो आहे.",
            "{locality} येथे {place} कचरा रस्त्यावर पसरला असून सफाई कामगार येत नाहीत.",
            "{place} ओला आणि सुका कचरा एकत्र टाकला जातो, {locality}.",
        ],
    },
    "illegal_dumping": {
        "en": [
            "People are dumping construction debris {place} in {locality} at night.",
            "A truck unloads malba {place}, {locality}, and the spot has become an illegal dump yard.",
            "Household waste from outside wards is being thrown {place} in {locality}.",
            "The vacant plot {place} in {locality} is now a garbage dumping ground.",
        ],
        "hi": [
            "{locality} में {place} रात को निर्माण मलबा फेंका जा रहा है।",
            "{place} ट्रक से मलबा गिराया जाता है, {locality}, यह जगह अवैध डंपिंग स्थल बन गई है।",
            "बाहर के इलाकों का कचरा {place} फेंका जा रहा है, {locality}।",
            "{locality} का खाली प्लॉट {place} अब कचरा डंपिंग ग्राउंड बन गया है।",
        ],
        "mr": [
            "{locality} मध्ये {place} रात्री बांधकामाचा राडारोडा टाकला जातो.",
            "{place} ट्रकमधून मलबा टाकतात, {locality}, ही जागा बेकायदा डंपिंग स्पॉट झाली आहे.",
            "इतर भागातील कचरा {place} आणून टाकला जातो, {locality}.",
            "{locality} मधील मोकळा भूखंड {place} आता कचरा डेपो झाला आहे.",
        ],
    },
    "sewage_overflow": {
        "en": [
            "Sewage is overflowing from the manhole {place} in {locality}.",
            "The drainage chamber {place}, {locality}, is choked and dirty water flows on the road.",
            "Gutter water is entering our compound {place} in {locality} and the stench is unbearable.",
            "The sewer line {place} in {locality} is blocked again and waste water is on the street.",
        ],
        "hi": [
            "{locality} में {place} मैनहोल से सीवेज बाहर आ रहा है।",
            "{place} ड्रेनेज चेंबर जाम है, {locality}, और गंदा पानी सड़क पर बह रहा है।",
            "नाली का पानी हमारे परिसर में घुस रहा है {place}, {locality}, बदबू असहनीय है।",
            "{locality} में {place} सीवर लाइन फिर से बंद हो गई है।",
        ],
        "mr": [
            "{locality} मध्ये {place} मॅनहोलमधून सांडपाणी बाहेर येत आहे.",
            "{place} ड्रेनेज चेंबर तुंबले आहे, {locality}, आणि घाण पाणी रस्त्यावर वाहते.",
            "गटाराचे पाणी आमच्या सोसायटीत शिरत आहे {place}, {locality}; दुर्गंधी असह्य आहे.",
            "{locality} येथे {place} गटार लाइन पुन्हा तुंबली असून सांडपाणी रस्त्यावर आहे.",
        ],
    },
    "drainage_waterlogging": {
        "en": [
            "Water logs up to knee height {place} in {locality} after every shower.",
            "The storm water drain {place}, {locality}, is blocked so the road floods.",
            "Rain water does not drain out {place} in {locality} and two-wheelers skid there.",
            "Stagnant water has collected {place} in {locality} for days and mosquitoes are breeding.",
        ],
        "hi": [
            "{locality} में {place} हर बारिश के बाद घुटनों तक पानी भर जाता है।",
            "{place} पावसाली नाली बंद है, {locality}, इसलिए सड़क पर जलभराव होता है।",
            "{locality} में {place} बारिश का पानी निकलता ही नहीं, दोपहिया वाहन फिसलते हैं।",
            "{place} कई दिनों से पानी जमा है, {locality}, मच्छर पनप रहे हैं।",
        ],
        "mr": [
            "{locality} मध्ये {place} प्रत्येक पावसानंतर गुडघाभर पाणी साचते.",
            "{place} पावसाळी गटार तुंबल्याने रस्त्यावर पाणी तुंबते, {locality}.",
            "{locality} येथे {place} पावसाचे पाणी वाहून जात नाही, दुचाकी घसरतात.",
            "{place} अनेक दिवसांपासून पाणी साचले आहे, {locality}, डासांची पैदास होते.",
        ],
    },
    "water_supply": {
        "en": [
            "No water has come in the taps {place} in {locality}.",
            "Water supply {place}, {locality}, stops without any notice and we buy tankers.",
            "Only fifteen minutes of water comes {place} in {locality}, at very low pressure.",
            "Taps are dry {place} in {locality} while the next lane gets full supply.",
        ],
        "hi": [
            "{locality} में {place} नल में पानी नहीं आ रहा है।",
            "{place} पानी की सप्लाई बिना सूचना बंद हो जाती है, {locality}, हमें टैंकर मंगाना पड़ता है।",
            "{locality} में {place} सिर्फ़ पंद्रह मिनट पानी आता है, वह भी बहुत कम प्रेशर में।",
            "{place} नल सूखे हैं, {locality}, जबकि बगल की गली में पूरा पानी आता है।",
        ],
        "mr": [
            "{locality} मध्ये {place} नळाला पाणी येत नाही.",
            "{place} पाणीपुरवठा कोणतीही सूचना न देता बंद होतो, {locality}; टँकर मागवावा लागतो.",
            "{locality} येथे {place} फक्त पंधरा मिनिटे आणि अत्यंत कमी दाबाने पाणी येते.",
            "{place} नळ कोरडे आहेत, {locality}, तर शेजारच्या गल्लीत पूर्ण पाणी येते.",
        ],
    },
    "water_leakage": {
        "en": [
            "A water pipeline is leaking {place} in {locality} and thousands of litres are wasted daily.",
            "The main line burst {place}, {locality}, and water is flowing on the road.",
            "There is continuous leakage from the valve {place} in {locality}.",
            "Drinking water is mixing with drain water due to a leak {place}, {locality}.",
        ],
        "hi": [
            "{locality} में {place} पाइपलाइन से रिसाव हो रहा है, रोज़ हज़ारों लीटर पानी बर्बाद।",
            "{place} मेन लाइन फूटी है, {locality}, और पानी सड़क पर बह रहा है।",
            "{locality} में {place} वाल्व से लगातार लीकेज हो रहा है।",
            "{place} लीकेज के कारण पीने का पानी नाली के पानी से मिल रहा है, {locality}।",
        ],
        "mr": [
            "{locality} मध्ये {place} जलवाहिनीला गळती असून रोज हजारो लिटर पाणी वाया जाते.",
            "{place} मुख्य जलवाहिनी फुटली आहे, {locality}, पाणी रस्त्यावर वाहत आहे.",
            "{locality} येथे {place} व्हॉल्व्हमधून सतत गळती होत आहे.",
            "{place} गळतीमुळे पिण्याचे पाणी गटाराच्या पाण्यात मिसळत आहे, {locality}.",
        ],
    },
    "street_light": {
        "en": [
            "The street light {place} in {locality} has not been working.",
            "All four poles {place}, {locality}, are dark and the stretch is pitch black at night.",
            "The lamp {place} in {locality} flickers and then switches off completely.",
            "Street lights stay off the whole night {place} in {locality}, women avoid that road.",
        ],
        "hi": [
            "{locality} में {place} स्ट्रीट लाइट बंद है।",
            "{place} चारों खंभों की बत्ती बंद है, {locality}, रात में घना अंधेरा रहता है।",
            "{locality} में {place} दिवा टिमटिमाकर पूरी तरह बुझ जाता है।",
            "{place} पूरी रात स्ट्रीट लाइट नहीं जलती, {locality}, महिलाएँ उस रास्ते से नहीं जातीं।",
        ],
        "mr": [
            "{locality} मध्ये {place} पथदिवा बंद आहे.",
            "{place} चारही खांबांवरील दिवे बंद असून रात्री पूर्ण अंधार असतो, {locality}.",
            "{locality} येथे {place} दिवा लुकलुकतो आणि नंतर पूर्ण बंद होतो.",
            "{place} रात्रभर पथदिवे लागत नाहीत, {locality}; महिला त्या रस्त्याने जात नाहीत.",
        ],
    },
    "road_pothole": {
        "en": [
            "There are deep potholes {place} in {locality} and two-wheelers fall daily.",
            "The road {place}, {locality}, has broken completely after the patchwork washed away.",
            "A crater has formed {place} in {locality}; autos refuse to come inside.",
            "The tar layer {place} in {locality} has come off and only gravel is left.",
        ],
        "hi": [
            "{locality} में {place} गहरे गड्ढे हैं, रोज़ दोपहिया गिरते हैं।",
            "{place} सड़क पूरी तरह टूट गई है, {locality}, पैचवर्क बह गया।",
            "{locality} में {place} बड़ा गड्ढा बन गया है, ऑटो अंदर आने से मना करते हैं।",
            "{place} सड़क की तारकोल की परत उखड़ गई है, {locality}, सिर्फ़ गिट्टी बची है।",
        ],
        "mr": [
            "{locality} मध्ये {place} मोठे खड्डे असून रोज दुचाकीस्वार पडतात.",
            "{place} रस्ता पूर्णपणे उखडला आहे, {locality}; पॅचवर्क वाहून गेले.",
            "{locality} येथे {place} मोठा खड्डा पडला आहे, रिक्षा आत येण्यास नकार देतात.",
            "{place} रस्त्यावरील डांबराचा थर निघाला असून फक्त खडी शिल्लक आहे, {locality}.",
        ],
    },
    "stray_animals": {
        "en": [
            "A pack of stray dogs sits {place} in {locality} and chases schoolchildren.",
            "Stray cattle block the road {place}, {locality}, and have caused two accidents.",
            "Dogs bite people {place} in {locality}; three cases in the past month.",
            "Pigs roam near the garbage point {place} in {locality}.",
        ],
        "hi": [
            "{locality} में {place} आवारा कुत्तों का झुंड बैठा रहता है और बच्चों के पीछे भागता है।",
            "{place} आवारा मवेशी सड़क रोक देते हैं, {locality}, दो हादसे हो चुके हैं।",
            "{locality} में {place} कुत्ते लोगों को काट रहे हैं, पिछले महीने तीन मामले हुए।",
            "{place} कचरा पॉइंट के पास सूअर घूमते रहते हैं, {locality}।",
        ],
        "mr": [
            "{locality} मध्ये {place} भटक्या कुत्र्यांचा कळप बसतो आणि शाळकरी मुलांच्या मागे धावतो.",
            "{place} मोकाट गुरे रस्ता अडवतात, {locality}; दोन अपघात झाले आहेत.",
            "{locality} येथे {place} कुत्री लोकांना चावत आहेत, मागील महिन्यात तीन घटना घडल्या.",
            "{place} कचरा पॉइंटजवळ डुकरे फिरत असतात, {locality}.",
        ],
    },
    "public_toilet": {
        "en": [
            "The public toilet {place} in {locality} has no water and is unusable.",
            "Doors of the community toilet {place}, {locality}, are broken and there is no light inside.",
            "The urinal {place} in {locality} is never cleaned and the smell spreads to the bus stop.",
            "The toilet block {place} in {locality} is locked while the caretaker is absent.",
        ],
        "hi": [
            "{locality} में {place} सार्वजनिक शौचालय में पानी नहीं है, उपयोग लायक नहीं।",
            "{place} सामुदायिक शौचालय के दरवाज़े टूटे हैं, {locality}, अंदर बत्ती भी नहीं है।",
            "{locality} में {place} मुतारी कभी साफ़ नहीं होती, बदबू बस स्टॉप तक जाती है।",
            "{place} शौचालय बंद रहता है और केयरटेकर गायब है, {locality}।",
        ],
        "mr": [
            "{locality} मध्ये {place} सार्वजनिक शौचालयात पाणी नाही, वापरण्यायोग्य नाही.",
            "{place} सामुदायिक स्वच्छतागृहाचे दरवाजे तुटलेले आहेत, {locality}, आत दिवाही नाही.",
            "{locality} येथे {place} मुतारी कधीच साफ होत नाही, दुर्गंधी बस थांब्यापर्यंत येते.",
            "{place} शौचालय बंद असून केअरटेकर जागेवर नसतो, {locality}.",
        ],
    },
    "tree_hazard": {
        "en": [
            "A large branch is hanging over the road {place} in {locality} and may fall any time.",
            "The tree {place}, {locality}, is leaning on the electric wires.",
            "A half-uprooted tree {place} in {locality} is dangerous for parked vehicles.",
            "Dead branches fall {place} in {locality} whenever there is wind.",
        ],
        "hi": [
            "{locality} में {place} पेड़ की बड़ी डाली सड़क पर झुकी है, कभी भी गिर सकती है।",
            "{place} पेड़ बिजली के तारों पर झुका हुआ है, {locality}।",
            "{locality} में {place} आधा उखड़ा पेड़ खड़ी गाड़ियों के लिए खतरा है।",
            "{place} हवा चलते ही सूखी डालियाँ गिरती हैं, {locality}।",
        ],
        "mr": [
            "{locality} मध्ये {place} झाडाची मोठी फांदी रस्त्यावर झुकली असून कधीही पडू शकते.",
            "{place} झाड विजेच्या तारांवर कलले आहे, {locality}.",
            "{locality} येथे {place} अर्धवट उन्मळलेले झाड उभ्या वाहनांसाठी धोकादायक आहे.",
            "{place} वारा सुटताच सुकलेल्या फांद्या पडतात, {locality}.",
        ],
    },
    "noise_construction": {
        "en": [
            "Construction work goes on past midnight {place} in {locality}.",
            "Hammering and cutting noise from the site {place}, {locality}, starts at 6 am.",
            "RMC trucks idle with loud engines {place} in {locality} the whole night.",
            "Loudspeakers at the site {place} in {locality} exceed every noise limit.",
        ],
        "hi": [
            "{locality} में {place} आधी रात के बाद भी निर्माण कार्य चलता है।",
            "{place} साइट से हथौड़े और कटिंग का शोर सुबह छह बजे शुरू हो जाता है, {locality}।",
            "{locality} में {place} आरएमसी ट्रक पूरी रात तेज़ आवाज़ में खड़े रहते हैं।",
            "{place} साइट के लाउडस्पीकर हर ध्वनि सीमा पार कर रहे हैं, {locality}।",
        ],
        "mr": [
            "{locality} मध्ये {place} मध्यरात्रीनंतरही बांधकाम सुरू असते.",
            "{place} साइटवरील हातोडा आणि कटिंगचा आवाज सकाळी सहा वाजता सुरू होतो, {locality}.",
            "{locality} येथे {place} आरएमसी ट्रक रात्रभर मोठ्या आवाजात उभे असतात.",
            "{place} साइटवरील लाउडस्पीकर ध्वनिमर्यादा ओलांडत आहेत, {locality}.",
        ],
    },
}

# --------------------------------------------------------------------------- #
# Modifier clause pools
# --------------------------------------------------------------------------- #

#: Duration clauses, each tagged with the grammatical case its unit noun needs.
#: Hindi and Marathi inflect the noun differently before a postposition
#: ("3 दिनों से") than in a bare predicate ("3 दिन हो गए हैं"), and using one form
#: everywhere produces text a native speaker immediately reads as machine-made.
DURATION_CLAUSES: Dict[Lang, List[Tuple[str, str]]] = {
    "en": [
        ("For the last {n} {unit}, ", "direct"),
        ("Since {n} {unit}, ", "direct"),
        ("It has been {n} {unit} now - ", "direct"),
        ("{n} {unit} have passed and ", "direct"),
        ("", "direct"),
    ],
    "hi": [
        ("पिछले {n} {unit} से ", "oblique"),
        ("{n} {unit} हो गए हैं, ", "direct"),
        ("बीते {n} {unit} से ", "oblique"),
        ("", "direct"),
    ],
    "mr": [
        ("गेल्या {n} {unit}पासून ", "oblique"),
        ("{n} {unit} झाले, ", "direct"),
        ("मागील {n} {unit}पासून ", "oblique"),
        ("", "direct"),
    ],
}

#: ``language -> case -> unit -> surface form``.
DURATION_UNITS: Dict[Lang, Dict[str, Dict[str, str]]] = {
    "en": {
        "direct": {"day": "days", "week": "weeks", "month": "months"},
        "oblique": {"day": "days", "week": "weeks", "month": "months"},
        "singular": {"day": "day", "week": "week", "month": "month"},
    },
    "hi": {
        "direct": {"day": "दिन", "week": "हफ्ते", "month": "महीने"},
        "oblique": {"day": "दिनों", "week": "हफ्तों", "month": "महीनों"},
    },
    "mr": {
        "direct": {"day": "दिवस", "week": "आठवडे", "month": "महिने"},
        "oblique": {"day": "दिवसां", "week": "आठवड्यां", "month": "महिन्यां"},
    },
}

RECURRENCE_CLAUSES: Dict[Lang, List[str]] = {
    "en": [
        " This problem has started again.", " The same issue is back once more.",
        " It is the same complaint yet again.", " The problem recurred within days of the repair.",
    ],
    "hi": [
        " यह समस्या फिर से शुरू हो गई है।", " वही दिक्कत दोबारा आ गई है।",
        " फिर वही शिकायत करनी पड़ रही है।", " मरम्मत के कुछ ही दिन बाद समस्या फिर लौट आई।",
    ],
    "mr": [
        " ही समस्या पुन्हा सुरू झाली आहे.", " तोच त्रास परत सुरू झाला आहे.",
        " पुन्हा एकदा तीच तक्रार करावी लागत आहे.", " दुरुस्तीनंतर काही दिवसांतच समस्या पुन्हा उद्भवली.",
    ],
}

NO_ACTION_CLAUSES: Dict[Lang, List[str]] = {
    "en": [
        " My earlier complaint was closed but no work was done.",
        " I have complained three times and no action has been taken.",
        " The ticket was marked resolved without anyone visiting.",
        " Nobody from the ward office came even once.",
    ],
    "hi": [
        " मेरी पिछली शिकायत बंद कर दी गई पर काम कुछ नहीं हुआ।",
        " मैंने तीन बार शिकायत की, कोई कार्रवाई नहीं हुई।",
        " बिना किसी के आए ही शिकायत निपटाई हुई दिखा दी गई।",
        " वार्ड कार्यालय से कोई एक बार भी नहीं आया।",
    ],
    "mr": [
        " माझी आधीची तक्रार बंद केली पण काम काहीही झाले नाही.",
        " मी तीन वेळा तक्रार केली, कारवाई झाली नाही.",
        " कोणीही न येताच तक्रार निकाली काढल्याचे दाखवले आहे.",
        " प्रभाग कार्यालयातून एकदाही कोणी आले नाही.",
    ],
}

IMPACT_CLAUSES: Dict[Lang, List[str]] = {
    "en": [
        " School children pass from here every morning.",
        " There is a hospital right next to this spot.",
        " Senior citizens in our society are falling ill.",
        " Dengue cases have already been reported in this lane.",
        " It is a serious accident risk.",
        "", "",
    ],
    "hi": [
        " यहाँ से रोज़ सुबह स्कूल के बच्चे गुज़रते हैं।",
        " इस जगह के ठीक बगल में अस्पताल है।",
        " हमारी सोसाइटी के बुजुर्ग बीमार पड़ रहे हैं।",
        " इस गली में डेंगू के मामले आ चुके हैं।",
        " यह गंभीर दुर्घटना का खतरा है।",
        "", "",
    ],
    "mr": [
        " येथून रोज सकाळी शाळकरी मुले जातात.",
        " या ठिकाणाच्या अगदी शेजारी रुग्णालय आहे.",
        " आमच्या सोसायटीतील ज्येष्ठ नागरिक आजारी पडत आहेत.",
        " या गल्लीत डेंगूचे रुग्ण आढळले आहेत.",
        " हा गंभीर अपघाताचा धोका आहे.",
        "", "",
    ],
}

URGENCY_CLAUSES: Dict[Lang, List[str]] = {
    "en": [" Please attend to it urgently.", " Kindly take immediate action.", "", ""],
    "hi": [" कृपया तुरंत ध्यान दें।", " कृपया तत्काल कार्रवाई करें।", "", ""],
    "mr": [" कृपया तातडीने लक्ष द्यावे.", " कृपया ताबडतोब कारवाई करावी.", "", ""],
}

#: One-off complaints that must *not* form persistent problems.  They keep the
#: evaluation honest: a good system should leave most of these as noise.
NOISE_TEMPLATES: Dict[Lang, List[str]] = {
    "en": [
        "Property tax receipt is not downloading from the portal.",
        "Please issue a duplicate birth certificate for my daughter.",
        "The ward office staff was rude when I visited for a mutation entry.",
        "Request to install a new bus shelter on our road.",
        "Hawkers have encroached the footpath near my shop.",
        "The community garden needs new benches.",
        "My water bill shows double the usual amount this quarter.",
        "Request for a speed breaker outside the school gate.",
        "Stray kite string injured a bird near the lake.",
        "The swimming pool timings should be extended in summer.",
    ],
    "hi": [
        "पोर्टल से संपत्ति कर की रसीद डाउनलोड नहीं हो रही है।",
        "कृपया मेरी बेटी का डुप्लिकेट जन्म प्रमाणपत्र जारी करें।",
        "म्यूटेशन के लिए गया था, वार्ड कार्यालय के कर्मचारी ने बदतमीज़ी की।",
        "हमारी सड़क पर नया बस शेल्टर लगाने का निवेदन है।",
        "मेरी दुकान के पास फेरीवालों ने फुटपाथ घेर लिया है।",
        "सामुदायिक बगीचे में नई बेंच लगवाई जाएँ।",
        "इस तिमाही का पानी का बिल दोगुना आया है।",
        "स्कूल गेट के बाहर स्पीड ब्रेकर लगाने की माँग है।",
    ],
    "mr": [
        "पोर्टलवरून मालमत्ता कराची पावती डाउनलोड होत नाही.",
        "कृपया माझ्या मुलीचा दुय्यम जन्म दाखला द्यावा.",
        "फेरफार नोंदीसाठी गेलो असता प्रभाग कार्यालयातील कर्मचाऱ्याने उद्धट वर्तन केले.",
        "आमच्या रस्त्यावर नवीन बस निवारा उभारावा ही विनंती.",
        "माझ्या दुकानाजवळ फेरीवाल्यांनी फुटपाथ अडवला आहे.",
        "सामुदायिक बागेत नवीन बाके बसवावीत.",
        "या तिमाहीचे पाणी बिल दुप्पट आले आहे.",
        "शाळेच्या गेटबाहेर गतिरोधक बसवण्याची मागणी आहे.",
    ],
}

#: Severity hint per category, used as the base level before modifiers.
BASE_SEVERITY: Dict[str, str] = {
    "garbage_collection": "moderate",
    "illegal_dumping": "moderate",
    "sewage_overflow": "high",
    "drainage_waterlogging": "high",
    "water_supply": "high",
    "water_leakage": "moderate",
    "street_light": "moderate",
    "road_pothole": "high",
    "stray_animals": "high",
    "public_toilet": "moderate",
    "tree_hazard": "critical",
    "noise_construction": "low",
}

CHANNELS: Tuple[str, ...] = ("app", "web", "helpline", "whatsapp", "walk-in", "twitter")


#: Clauses used when the stated duration is exactly one day.  All three
#: languages inflect the verb for a singular subject ("1 day *has* passed",
#: "एक दिन हो गया है", "एक दिवस झाला"), so the plural clauses above cannot
#: simply be reused with n=1.  Only days occur here: shorter spans round up to a
#: day, and weeks and months are only emitted from two upwards.
SINGULAR_DURATION_CLAUSES: Dict[Lang, List[str]] = {
    "en": ["For the past day, ", "Since yesterday, ", "It has been a day now - ", ""],
    "hi": [
        "पिछले एक दिन से ",
        "एक दिन हो गया है, ",
        "कल से ",
        "",
    ],
    "mr": [
        "गेल्या एका दिवसापासून ",
        "एक दिवस झाला, ",
        "कालपासून ",
        "",
    ],
}
