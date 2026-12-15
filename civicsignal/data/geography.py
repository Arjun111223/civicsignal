# -*- coding: utf-8 -*-
"""City geography: wards, localities and landmark micro-locations.

Coordinates are real approximate centroids for Pune, India, which keeps the
geospatial clustering realistic (degree-to-metre conversion, ward boundaries and
plausible inter-locality distances).  Each locality carries Devanagari aliases
so that a Marathi or Hindi complaint naming the same place is still resolvable
by the NER gazetteer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Locality:
    name: str
    ward: str
    lat: float
    lon: float
    aliases: Tuple[str, ...] = ()


LOCALITIES: Tuple[Locality, ...] = (
    Locality("Kothrud", "Kothrud-Bavdhan", 18.5074, 73.8077, ("कोथरूड",)),
    Locality("Warje", "Warje-Karvenagar", 18.4820, 73.8020, ("वारजे", "वारजे माळवाडी")),
    Locality("Karvenagar", "Warje-Karvenagar", 18.4890, 73.8186, ("कर्वेनगर",)),
    Locality("Aundh", "Aundh-Baner", 18.5593, 73.8072, ("औंध",)),
    Locality("Baner", "Aundh-Baner", 18.5590, 73.7868, ("बाणेर",)),
    Locality("Balewadi", "Aundh-Baner", 18.5750, 73.7700, ("बालेवाडी",)),
    Locality("Pashan", "Aundh-Baner", 18.5362, 73.7899, ("पाषाण",)),
    Locality("Hadapsar", "Hadapsar-Mundhwa", 18.5089, 73.9260, ("हडपसर",)),
    Locality("Magarpatta", "Hadapsar-Mundhwa", 18.5155, 73.9280, ("मगरपट्टा",)),
    Locality("Mundhwa", "Hadapsar-Mundhwa", 18.5362, 73.9298, ("मुंढवा",)),
    Locality("Kharadi", "Nagar Road-Vadgaonsheri", 18.5515, 73.9410, ("खराडी",)),
    Locality("Viman Nagar", "Nagar Road-Vadgaonsheri", 18.5679, 73.9143, ("विमान नगर", "विमाननगर")),
    Locality("Kalyani Nagar", "Nagar Road-Vadgaonsheri", 18.5480, 73.9020, ("कल्याणी नगर",)),
    Locality("Wagholi", "Nagar Road-Vadgaonsheri", 18.5802, 73.9790, ("वाघोली",)),
    Locality("Yerwada", "Yerwada-Kalas-Dhanori", 18.5510, 73.8900, ("येरवडा",)),
    Locality("Vishrantwadi", "Yerwada-Kalas-Dhanori", 18.5679, 73.8762, ("विश्रांतवाडी",)),
    Locality("Dhanori", "Yerwada-Kalas-Dhanori", 18.5890, 73.8900, ("धानोरी",)),
    Locality("Katraj", "Dhankawadi-Sahakarnagar", 18.4575, 73.8677, ("कात्रज",)),
    Locality("Dhankawadi", "Dhankawadi-Sahakarnagar", 18.4636, 73.8537, ("धनकवडी",)),
    Locality("Bibwewadi", "Bibwewadi", 18.4744, 73.8640, ("बिबवेवाडी",)),
    Locality("Market Yard", "Bibwewadi", 18.4865, 73.8650, ("मार्केट यार्ड", "गुलटेकडी")),
    Locality("Kondhwa", "Kondhwa-Yewalewadi", 18.4678, 73.8898, ("कोंढवा",)),
    Locality("Wanowrie", "Wanowrie-Ramtekdi", 18.4866, 73.8990, ("वानवडी",)),
    Locality("Shivajinagar", "Shivajinagar-Ghole Road", 18.5308, 73.8478, ("शिवाजीनगर",)),
    Locality("Deccan", "Shivajinagar-Ghole Road", 18.5158, 73.8415, ("डेक्कन",)),
    Locality("Erandwane", "Shivajinagar-Ghole Road", 18.5080, 73.8300, ("एरंडवणे",)),
    Locality("Camp", "Bhavani Peth", 18.5125, 73.8800, ("कॅम्प", "कॅम्प परिसर")),
    Locality("Bhavani Peth", "Bhavani Peth", 18.5090, 73.8660, ("भवानी पेठ",)),
    Locality("Kasba Peth", "Kasba-Vishrambaug", 18.5196, 73.8553, ("कसबा पेठ",)),
    Locality("Sinhagad Road", "Sinhagad Road", 18.4740, 73.8270, ("सिंहगड रोड",)),
    Locality("Narhe", "Sinhagad Road", 18.4560, 73.8120, ("नऱ्हे", "नरहे")),
    Locality("Wakad", "Aundh-Baner", 18.5984, 73.7627, ("वाकड",)),
    Locality("Pimple Saudagar", "Aundh-Baner", 18.5987, 73.7975, ("पिंपळे सौदागर",)),
    Locality("Hinjawadi", "Aundh-Baner", 18.5912, 73.7389, ("हिंजवडी",)),
)

LOCALITY_BY_NAME: Dict[str, Locality] = {loc.name: loc for loc in LOCALITIES}
WARDS: Tuple[str, ...] = tuple(sorted({loc.ward for loc in LOCALITIES}))

#: Every surface form (English + Devanagari) that should resolve to a locality.
LOCALITY_SURFACE_FORMS: Dict[str, str] = {}
for _loc in LOCALITIES:
    LOCALITY_SURFACE_FORMS[_loc.name.lower()] = _loc.name
    for _alias in _loc.aliases:
        LOCALITY_SURFACE_FORMS[_alias.lower()] = _loc.name

#: Micro-locations used to anchor a problem inside a locality.  A persistent
#: problem lives at *one* of these, which is why geographic proximity carries
#: information beyond the locality label.
LANDMARKS: Dict[str, Tuple[str, ...]] = {
    "en": (
        "near the bus stop", "beside the municipal school", "opposite the market gate",
        "near Sai Chowk", "in Lane 5", "behind the community hall",
        "near the primary health centre", "at the main chowk", "near the temple",
        "outside the housing society gate", "near the vegetable market",
        "beside the garden entrance", "near the railway crossing", "at the service road",
    ),
    "hi": (
        "बस स्टॉप के पास", "नगर निगम स्कूल के बगल में", "मार्केट गेट के सामने",
        "साई चौक के पास", "गली नंबर 5 में", "सामुदायिक भवन के पीछे",
        "प्राथमिक स्वास्थ्य केंद्र के पास", "मुख्य चौक पर", "मंदिर के पास",
        "सोसाइटी गेट के बाहर", "सब्ज़ी मंडी के पास", "बगीचे के प्रवेश द्वार के पास",
        "रेलवे क्रॉसिंग के पास", "सर्विस रोड पर",
    ),
    "mr": (
        "बस थांब्याजवळ", "महापालिका शाळेशेजारी", "मार्केट गेटसमोर",
        "साई चौकाजवळ", "गल्ली क्रमांक 5 मध्ये", "सामाजिक सभागृहाच्या मागे",
        "प्राथमिक आरोग्य केंद्राजवळ", "मुख्य चौकात", "मंदिराजवळ",
        "सोसायटी गेटबाहेर", "भाजी मंडईजवळ", "बागेच्या प्रवेशद्वाराजवळ",
        "रेल्वे क्रॉसिंगजवळ", "सर्व्हिस रोडवर",
    ),
}

#: Metres per degree at Pune's latitude (~18.5 N); used to place points.
METRES_PER_DEG_LAT = 110_574.0
METRES_PER_DEG_LON = 105_000.0  # 111320 * cos(18.5 deg)


def offset_point(lat: float, lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
    """Shift a coordinate by a metre offset (flat-earth approximation)."""
    return lat + north_m / METRES_PER_DEG_LAT, lon + east_m / METRES_PER_DEG_LON


def locality_list() -> List[Locality]:
    return list(LOCALITIES)


#: Maps any landmark phrase (in any of the three languages) to its English form,
#: so that an administrator-facing headline stays in one language even when the
#: supporting complaints were filed in another.
LANDMARK_CANONICAL: Dict[str, str] = {}
for _lang, _phrases in LANDMARKS.items():
    for _index, _phrase in enumerate(_phrases):
        LANDMARK_CANONICAL[_phrase] = LANDMARKS["en"][_index]


def canonical_landmark(phrase: str) -> str:
    """Return the English form of a landmark phrase, or the phrase unchanged."""
    return LANDMARK_CANONICAL.get(phrase, phrase)
