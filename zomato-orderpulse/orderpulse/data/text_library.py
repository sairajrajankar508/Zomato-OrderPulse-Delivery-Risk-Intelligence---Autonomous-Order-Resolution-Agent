"""Template text for the synthetic kitchen notes and support tickets."""

from functools import lru_cache

CUISINES = [
    "North Indian",
    "Biryani",
    "South Indian",
    "Chinese",
    "Pizza",
    "Desserts",
    "Street Food",
]
DISHES = [
    "biryani",
    "paneer tikka",
    "masala dosa",
    "butter chicken",
    "veg pizza",
    "hakka noodles",
    "dal makhani",
    "gulab jamun",
    "momos",
    "chole bhature",
]

DELAY_NOTES = [
    "gas khatam, 10 min extra",
    "bulk order ahead",
    "Biryani batch delayed, 2 large party orders ahead",
    "staff kam hai aaj",
    "tandoor issue, thoda time lagega",
    "rice abhi cook ho raha hai",
    "party order chal raha hai",
    "light gayi thi, late start",
    "packing material khatam",
    "chef break pe hai, 5 min",
    "bahut rush hai",
    "oven not heating properly",
    "ingredient shortage, arranging",
    "dough prep pending",
    "long queue in kitchen",
    "running 15 min behind",
    "fryer down, using backup",
    "delivery window crowded",
    "new staff, slow today",
    "stock refill ho raha hai",
    "paneer fresh ban raha hai",
    "gravy dobara banana pada",
    "system hang, order late dikha",
    "match ki wajah se orders zyada",
    "festival rush, please wait",
    "water supply issue",
    "exhaust band, slow cooking",
    "double order ek saath aaya",
    "special request, extra time",
    "dessert setting, 10 more min",
]
NORMAL_NOTES = [
    "order ready on time",
    "packing done",
    "preparing now",
    "extra spicy as requested",
    "no onion no garlic",
    "cutlery added",
    "thoda kam teekha",
    "fresh batch ready",
    "seal check done",
    "chutney alag pack kiya",
    "raita included",
    "less oil request noted",
    "ready at counter",
    "rider can collect",
    "jain preparation",
    "extra cheese added",
    "separate bags used",
    "all items checked",
    "hot bag me rakha hai",
    "quick item, 5 min",
    "standard prep",
    "smooth service",
    "no special instructions",
    "bill attached",
    "items verified",
    "sauce sachets added",
    "gravy double sealed",
    "dosa crisp packed",
    "drinks chilled",
    "ready to dispatch",
]

_OPENERS = ["", "bhai ", "Hi, ", "Hello team, ", "Yaar "]
_BODIES = {
    "late_delivery": [
        "{mins} min ho gaye, {dish} abhi tak nahi aaya",
        "my order is {mins} minutes late, where is it??",
        "order kab aayega?? {mins} min se wait kar raha hu",
        "Order {mins} min late hai aur rider call nahi utha raha. Kya scene hai?",
        "delivery took {mins} minutes, this is not acceptable",
    ],
    "cold_food": [
        "{dish} was completely cold",
        "khana thanda aaya, {dish} bilkul thanda tha, refund chahiye",
        "the {dish} arrived cold and soggy",
        "{mins} min baad {dish} aaya woh bhi thanda",
        "food not hot at all, {dish} was like fridge se nikala",
    ],
    "missing_item": [
        "{dish} is missing from my order",
        "bhai {dish} to aaya hi nahi",
        "I paid for {dish} but it was not in the bag",
        "ek item kam hai, {dish} nahi mila",
        "incomplete order, where is my {dish}?",
    ],
    "spillage": [
        "the gravy spilled in the bag, {dish} is ruined",
        "poora {dish} bag mein gir gaya",
        "packet leak ho gaya, sab kharab",
        "{dish} container was open and everything spilled",
        "spillage in my order, {dish} is all over",
    ],
    "wrong_order": [
        "I ordered {dish} but got something else",
        "galat order aaya hai, maine {dish} mangaya tha",
        "wrong item delivered instead of {dish}",
        "ye mera order nahi hai, {dish} kaha hai",
        "you sent the wrong food, I wanted {dish}",
    ],
    "refund_abuse": [
        "paisa wapas karo, {dish} bekar tha",
        "I want full refund for {dish} again",
        "full refund chahiye warna complaint karunga",
        "refund the whole amount now, {dish} was bad",
        "phir se same problem, poora refund do",
    ],
}


@lru_cache(maxsize=1)
def ticket_templates() -> dict[str, list[str]]:
    """The 150 templates: five openers times five bodies for each intent."""
    return {k: [o + b for o in _OPENERS for b in bodies] for k, bodies in _BODIES.items()}
