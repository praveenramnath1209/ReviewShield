import os
import re
import random
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Set

# Configuration
ORIGINAL_DATASET_PATH = "dataset/master_fake_review_dataset.csv"
OUTPUT_DATASET_PATH = "dataset/master_fake_review_dataset_100k.csv"
TARGET_TOTAL = 100000
TARGET_CLASS = 50000

random.seed(42)

# Category definitions
CATEGORIES = [
    'Electronics', 'Mobiles', 'Laptops', 'Books', 'Kitchen', 'Furniture',
    'Shoes', 'Clothing', 'Beauty', 'Sports', 'Toys', 'Automotive',
    'Health', 'Gaming', 'Home Appliances'
]

# Vocabulary Pools
PROS_POOLS = {
    'Electronics': ["excellent sound clarity", "very long battery life", "quick charging time", "bluetooth connects instantly", "sturdy build quality", "lightweight design", "clear microphone pickup", "solid range on wireless"],
    'Mobiles': ["stunning OLED screen", "camera takes crisp night photos", "super smooth 120Hz display", "face unlock is extremely fast", "sleek premium hand feel", "storage is generous", "signal reception is strong"],
    'Laptops': ["fast processor speeds", "keyboard is very tactile", "boots up in seconds", "display has vibrant colors", "aluminum body feels durable", "great port selection", "fans stay quiet under light load"],
    'Books': ["gripping storyline from page one", "well-developed characters", "heartwarming ending", "highly informative chapters", "very easy to read and follow", "pacing kept me hooked", "world-building is vivid"],
    'Kitchen': ["blends ice effortlessly", "non-stick surface works perfectly", "heats up very evenly", "very easy to clean", "durable stainless steel design", "dishwasher safe parts", "compact footprint on the counter"],
    'Furniture': ["cushions are firm yet comfy", "solid wood construction", "very easy to assemble", "modern minimalist look", "perfect fit for small living spaces", "joints feel sturdy", "finish looks premium"],
    'Shoes': ["excellent arch support", "feels like walking on clouds", "completely waterproof", "fits true to size", "no break-in period required", "grip on wet surfaces is great", "breathable mesh upper"],
    'Clothing': ["fabric is soft and breathable", "stitching is high quality", "fits perfectly around the waist", "retains shape after washing", "vibrant color doesn't fade", "pockets are actually useful", "layers well in cold weather"],
    'Beauty': ["leaves skin feeling hydrated", "absorbs quickly without grease", "helps reduce fine lines", "pleasant subtle scent", "improved skin texture in a week", "doesn't clog pores", "travel size is convenient"],
    'Sports': ["grip feels very secure", "material is highly durable", "lightweight and easy to carry", "improved my game performance", "adjustable straps are handy", "holds up well after heavy use", "comfortable during long sessions"],
    'Toys': ["keeps kids entertained for hours", "very durable plastic material", "no small choking hazard parts", "encourages creative building", "bright engaging colors", "easy for little hands to hold", "instructions are kid friendly"],
    'Automotive': ["increases engine efficiency", "wipes windshield completely streak-free", "bright illumination at night", "very simple plug-and-play install", "fits snugly without modification", "noticeably reduces road noise"],
    'Health': ["noticeable increase in energy level", "helps soothe joint aches", "very easy to swallow pills", "natural organic ingredients", "no weird aftertaste at all", "sleep quality improved gradually", "easy on the stomach"],
    'Gaming': ["responsive buttons with zero lag", "immersive surround sound", "comfortable for long sessions", "high frame rate performance", "excellent haptic feedback", "software customization is deep", "build quality feels premium"],
    'Home Appliances': ["runs incredibly quiet", "low energy consumption", "cleans dirty dishes perfectly", "powerful airflow options", "compact space-saving build", "controls are intuitive", "filters are easy to swap"]
}

CONS_POOLS = {
    'Electronics': ["bass is a bit muddy", "carrying cable is way too short", "touch controls are hyper sensitive", "carrying case feels cheap", "pairing drops occasionally"],
    'Mobiles': ["drains battery quickly on 5G", "lacks a headphone jack", "glass back is a fingerprint magnet", "pre-installed bloatware is annoying", "gets warm during long calls"],
    'Laptops': ["cooling fan gets noisy under load", "screen has noticeable glare in sunlight", "trackpad click is a bit mushy", "webcam quality is poor", "speakers sound a bit tinny"],
    'Books': ["middle sections felt slightly dragged", "some minor grammatical typos", "ending felt rushed", "characters made frustrating choices", "footnotes are a bit distracting"],
    'Kitchen': ["motor is very loud", "takes up too much counter space", "cleaning the blade area is tricky", "lid is hard to snap shut", "cord could be longer"],
    'Furniture': ["directions were slightly confusing", "box was extremely heavy to move", "fabric color is slightly darker than online photos", "a screw was missing in the box"],
    'Shoes': ["runs half a size too small", "soles are slightly stiff at first", "lacks ventilation, feet get warm", "laces are cheap and fray easily", "insole shifts around a bit"],
    'Clothing': ["wrinkles very easily", "runs slightly long in the sleeves", "requires delicate hand washing", "material is thinner than expected", "buttons feel a little loose"],
    'Beauty': ["bottle pump tends to clog", "takes a while to dry down", "slightly pricey for the amount", "can irritate sensitive skin types", "scent is stronger than expected"],
    'Sports': ["zippers feel a bit flimsy", "color options are limited", "carry bag is tight to fit it in", "handle grip wears down fast", "sizing chart runs small"],
    'Toys': ["requires many AA batteries (not included)", "stickers are hard to align", "instruction manual is vague", "pieces snap apart too easily", "paint chips after rough play"],
    'Automotive': ["instruction manual had no diagrams", "plastic brackets feel brittle", "slightly tight fit in older car models", "wiring harness is a bit short"],
    'Health': ["capsule size is fairly large", "effects take a few weeks to show", "bottle lid is tough to twist off", "bitter herbal taste", "packaging seal is flimsy"],
    'Gaming': ["headband feels tight after two hours", "software setup is confusing", "cord gets tangled easily", "RGB lighting is too bright", "companion app is buggy"],
    'Home Appliances': ["power cord doesn't reach far", "water tank is small, needs refills", "filters are expensive to replace", "startup cycle takes a while"]
}

TRANSITIONS = [
    "but", "however,", "although", "though", "yet,", "on the other hand,",
    "despite the fact that", "nevertheless,", "still,", "that said,", "even so,"
]

CONTEXT_GENUINE = [
    "Bought this last month for daily use.",
    "My partner got me this as a birthday present.",
    "Decided to try this after reading online reviews.",
    "I was skeptical at first, but decided to buy.",
    "Been using this product for about two weeks now.",
    "This was a replacement for an older unit that broke.",
    "Picked this up during a sale, wasn't sure what to expect.",
    "A friend recommended this after I complained about my old one.",
    "Needed something quick and this was in stock nearby.",
    "This is my second time buying from this brand."
]

RECOMMENDATION_GENUINE = [
    "Overall, it is a decent buy for the price point.",
    "Would definitely recommend it to anyone looking for a reliable option.",
    "Not perfect, but it gets the job done well.",
    "I would buy this again without hesitation.",
    "If you can get it on sale, it is totally worth it.",
    "Pros outweigh the cons in my opinion.",
    "It's not going to blow you away, but it's solid.",
    "Would consider other brands next time, but no regrets so far.",
    "Does what it says on the box, nothing more nothing less."
]

# ==================================================
# FAKE / DECEPTIVE REVIEW COMPONENTS
# Built compositionally from many independent pools so the
# model cannot simply memorize a handful of fixed sentences.
# ==================================================

FAKE_OPENERS = [
    "OMG", "Wow", "Honestly", "Literally", "Seriously", "Guys", "Y'all",
    "Listen", "Trust me", "I'm not exaggerating when I say", "No joke",
    "I never write reviews but", "First time reviewing anything but",
]

FAKE_SUPERLATIVE_CLAIMS = [
    "this is the best product I have ever bought in my entire life",
    "this completely changed my life overnight",
    "nothing else on the market even comes close to this",
    "this is hands down the greatest purchase of the year",
    "I cannot believe how perfect this is in every single way",
    "this exceeded every expectation I could possibly have had",
    "this is a total game changer that everyone needs to own",
    "I am obsessed, this deserves way more than five stars",
    "this is 100% worth every single penny and then some",
    "I would give this a million stars if I could",
    "this is unbelievably, ridiculously good, no exaggeration",
    "this is quite simply the greatest thing money can buy",
]

FAKE_URGENCY_CTA = [
    "Stop scrolling and buy this right now, you will thank me later.",
    "Don't wait, grab this before the price goes back up.",
    "Buy it today, you will not regret this decision.",
    "Add to cart immediately, this sells out fast for a reason.",
    "Everyone needs to own this, do not think twice.",
    "Click buy now, seriously, do it.",
]

FAKE_DISCLOSURE_INCENTIVE = [
    "I received this product for free in exchange for my honest review.",
    "The seller sent me this at no cost in exchange for a review.",
    "I got this as part of the Amazon Vine program at no charge.",
    "The brand reached out and offered me a full refund for posting a review.",
    "I was given a discount code by the company for writing this review.",
    "This was sent to me by the manufacturer for testing purposes.",
    "The seller messaged me offering a gift card if I left five stars.",
    "I was compensated by the brand's marketing team for this post.",
    "As an influencer partner, I received this item complimentary.",
    "The company promised a replacement unit if I left a positive review.",
    "I was paid by the seller to write this review.",
    "I run a review page and the brand paid me to post this.",
    "I got paid to try this out and share my opinion online.",
    "The company sponsored this post and gave me a small fee for it.",
    "This is a sponsored review, the brand covered my cost plus a bonus.",
    "I was hired by the company as part of their review campaign.",
    "Full disclosure, this was a paid partnership with the brand.",
    "I earn a commission if you buy through my link, just so you know.",
    "The manufacturer slipped me some cash to post this online.",
    "I was offered money by the company to leave positive feedback.",
]

FAKE_COMPLAINTS_OPENERS = [
    "Do not buy this!", "Avoid at all costs!", "Total scam!", "Buyer beware!",
    "Save your money!", "This is a warning to everyone!", "Stay far away from this!",
]

FAKE_COMPLAINTS_CLAIMS = [
    "it is a complete scam and the seller is lying to everyone",
    "it broke within five minutes of opening the box, absolute junk",
    "customer service was rude, useless, and never resolved anything",
    "this is a cheap knock-off, do not trust the positive reviews, they are fake",
    "it caused issues immediately and did not work at all, zero stars if possible",
    "a competitor brand offers twice the quality for half the price, go there instead",
    "the seller is scamming people, buy from literally anyone else",
    "this whole listing is fraudulent, I am reporting it",
]

BOT_FRAGMENTS = [
    "Great product", "Great quality", "Great price", "Easy to use", "Very nice",
    "Fast shipping", "Works well", "Good quality item", "Recommended", "Works perfectly",
    "Satisfied", "Highly recommend", "Five stars", "Would buy again", "Nice item",
]

MARKETING_BUZZWORDS = [
    "Revolutionary cutting-edge technology.",
    "Synergistic design optimized for peak maximum efficiency.",
    "Guaranteed satisfaction with industry-leading performance.",
    "Next-generation luxury aesthetic at an unbeatable price.",
    "Proprietary formula delivers instant noticeable results.",
    "Engineered with premium innovation for unmatched value.",
    "Best-in-class craftsmanship meets unbeatable affordability.",
    "State-of-the-art design redefines the entire category.",
]

FAKE_PERSONAL_EXAGGERATION = [
    "My doctor was shocked at how much this helped me.",
    "My whole family switched to this after seeing my results.",
    "Strangers stop me on the street to ask about this product.",
    "My life before this product feels like a completely different world.",
    "I've told literally everyone I know to buy this immediately.",
    "My therapist even asked me what changed because of this product.",
]

FAKE_MIRACLE_CLAIMS = [
    "this literally cured my back pain in one day",
    "this completely healed my chronic pain overnight",
    "this fixed a problem doctors couldn't fix for years",
    "I threw away all my other medication after using this",
    "this cured my insomnia after a single use",
    "my chronic headaches vanished after just one try",
    "this worked better than anything my doctor ever prescribed",
    "I felt a miracle happen within minutes of using this",
    "years of pain gone in a single day thanks to this",
    "this healed me faster than any treatment I've ever tried",
]

FAKE_PANIC_BUY_CTA = [
    "I've already ordered five more for my whole family.",
    "I bought ten of these to give to everyone I love.",
    "Ordering a dozen more before they run out.",
    "Already bought backups for every room in the house.",
    "Stocking up on these before the price goes up.",
]

FAKE_KEYWORD_FILLER = {
    'Electronics': "headset headphones earbud wireless bluetooth sound audio bass mic volume",
    'Mobiles': "smartphone mobile cell phone battery screen camera display charger case",
    'Laptops': "computer laptop notebook ram cpu storage keyboard screen trackpad battery",
    'Books': "book novel story reading author pages plot paperback kindle reader",
    'Kitchen': "blender mixer oven toaster cookware pan pot knife spoon kitchen",
    'Furniture': "sofa chair table desk bed cabinet drawer cushions wood furniture",
    'Shoes': "sneakers boots sandals running walking arch support size fit sole laces",
    'Clothing': "shirt pants jacket waist size fit fabric cotton wash colors thread",
    'Beauty': "cream serum lotion skin face moisturizer hair wash oil scent pump",
    'Sports': "ball racket bat glove net grip strap weight gym exercise workout",
    'Toys': "lego puzzle blocks doll action figure game kids play blocks toy",
    'Automotive': "car wiper headlight oil filter bulb engine tool charger mount",
    'Health': "vitamin pills capsule tablet energy sleep joint herbal organic health",
    'Gaming': "console controller keyboard mouse rgb latency audio gaming mic",
    'Home Appliances': "fridge vacuum cleaner fan heater dishwasher washer quiet power"
}

FAKE_CLOSERS = [
    "10/10 would recommend to anyone.", "Buy with confidence.", "You won't be disappointed, trust me.",
    "Best decision I ever made.", "Already ordered a second one.", "Can't recommend this enough.",
    "Everyone in my family owns one now.", "This deserves way more attention.",
]


def _maybe_noise(text: str) -> str:
    """Randomly injects realistic noise: extra exclamations, caps emphasis, minor typos."""
    r = random.random()
    if r < 0.30:
        text = text.rstrip(".") + random.choice(["!", "!!", "!!!"])
    if r < 0.15:
        words = text.split()
        if len(words) > 3:
            idx = random.randint(0, len(words) - 1)
            if words[idx].isalpha() and len(words[idx]) > 3:
                words[idx] = words[idx].upper()
        text = " ".join(words)
    if 0.15 <= r < 0.35:
        words = text.split()
        if len(words) > 2:
            idx = random.randint(0, len(words) - 1)
            w = words[idx]
            if len(w) > 4 and w.isalpha():
                words[idx] = w[:-2] + w[-1] + w[-2]
        text = " ".join(words)
    return text


def generate_review_text(label: str, category: str) -> str:
    """Generates unique, realistic reviews via compositional random assembly.

    Instead of picking one of a handful of fixed complete sentences, each review
    is assembled from several independently-sampled components. This produces a
    combinatorial space far larger than the training set, so the model has to
    learn statistical/stylistic patterns rather than memorize exact strings.
    """
    if label == "Genuine":
        context = random.choice(CONTEXT_GENUINE)
        pro = random.choice(PROS_POOLS[category])
        con = random.choice(CONS_POOLS[category])
        trans = random.choice(TRANSITIONS)
        rec = random.choice(RECOMMENDATION_GENUINE)

        if random.random() < 0.25:
            words = con.split()
            if len(words) > 1:
                idx = random.randint(0, len(words) - 1)
                if len(words[idx]) > 3:
                    words[idx] = words[idx][:-2] + words[idx][-1] + words[idx][-2]
            con = " ".join(words)

        pattern = random.choice([
            f"{context} The {pro}, {trans} {con}. {rec}",
            f"Honestly, the {con} is a bit annoying, {trans} it has {pro}. {rec}",
            f"{pro.capitalize()}. {context} My only complaint is that the {con}. Still, {rec.lower()}",
            f"I have mixed feelings. {pro} is nice, {trans} the {con} holds it back. {rec}",
            f"{context} {pro.capitalize()}, {trans} {con}. {rec}",
            f"After using it for a while: {pro}, {trans} {con} sometimes. {rec.lower()}",
        ])
        return pattern

    # ---- Fake / Deceptive review: compositional assembly ----
    style = random.choices(
        ["promotional", "disclosure", "attack", "bot", "marketing",
         "keyword_stuffed", "exaggeration", "miracle"],
        weights=[16, 18, 14, 9, 10, 9, 12, 12],
        k=1
    )[0]

    if style == "promotional":
        opener = random.choice(FAKE_OPENERS)
        claim = random.choice(FAKE_SUPERLATIVE_CLAIMS)
        pro = random.choice(PROS_POOLS[category])
        parts = [f"{opener}, {claim}."]
        if random.random() < 0.6:
            parts.append(f"The {pro} is incredible.")
        if random.random() < 0.5:
            parts.append(random.choice(FAKE_URGENCY_CTA))
        if random.random() < 0.4:
            parts.append(random.choice(FAKE_CLOSERS))
        text = " ".join(parts)

    elif style == "disclosure":
        # Incentivized / compensated review — a common real-world fake-review
        # pattern that generic hype templates miss entirely.
        disclosure = random.choice(FAKE_DISCLOSURE_INCENTIVE)
        pro = random.choice(PROS_POOLS[category])
        filler_choices = [
            f"Aside from that, the {pro} is great and I'd recommend it.",
            f"That said, I do like the {pro}.",
            "Overall I'm happy with it and giving it a positive rating.",
            f"It works well, especially the {pro}.",
        ]
        parts = [disclosure, random.choice(filler_choices)]
        if random.random() < 0.3:
            parts.append(random.choice(FAKE_CLOSERS))
        text = " ".join(parts)

    elif style == "attack":
        opener = random.choice(FAKE_COMPLAINTS_OPENERS)
        claim = random.choice(FAKE_COMPLAINTS_CLAIMS)
        con = random.choice(CONS_POOLS[category])
        text = f"{opener} {claim.capitalize()}. The {con} made it even worse, total waste of my time."

    elif style == "bot":
        n = random.randint(2, 4)
        frags = [random.choice(BOT_FRAGMENTS) for _ in range(n)]
        text = ". ".join(frags) + "."

    elif style == "marketing":
        buzz = random.choice(MARKETING_BUZZWORDS)
        claim = random.choice(FAKE_SUPERLATIVE_CLAIMS)
        text = f"{buzz} Honestly, {claim}."

    elif style == "exaggeration":
        claim = random.choice(FAKE_PERSONAL_EXAGGERATION)
        pro = random.choice(PROS_POOLS[category])
        text = f"{claim} The {pro} alone makes it worth it. {random.choice(FAKE_CLOSERS)}"

    elif style == "miracle":
        claim = random.choice(FAKE_MIRACLE_CLAIMS)
        opener = random.choice(FAKE_OPENERS)
        parts = [f"{opener}, {claim}."]
        if random.random() < 0.6:
            parts.append(random.choice(FAKE_PANIC_BUY_CTA))
        if random.random() < 0.4:
            parts.append(random.choice(FAKE_URGENCY_CTA))
        text = " ".join(parts)

    else:  # keyword_stuffed
        kws = FAKE_KEYWORD_FILLER[category].split()
        random.shuffle(kws)
        stuffed = " ".join(kws[:random.randint(4, 7)])
        claim = random.choice(FAKE_SUPERLATIVE_CLAIMS)
        text = f"Best {stuffed}. Honestly, {claim}."

    return _maybe_noise(text)


# ==================================================
# Quality Control and Expansion Engine
# ==================================================
def expand_and_calculate_bonus() -> None:
    print("==================================================")
    print("ReviewShield AI: Dataset Expansion Engine")
    print("==================================================")

    if not os.path.exists(ORIGINAL_DATASET_PATH):
        raise FileNotFoundError(f"Original dataset not found at {ORIGINAL_DATASET_PATH}")

    print(f"Loading base dataset from {ORIGINAL_DATASET_PATH}...")
    df_orig = pd.read_csv(ORIGINAL_DATASET_PATH)

    df_orig = df_orig[["review", "label", "rating", "category", "source"]]
    df_orig.dropna(inplace=True)
    df_orig["source"] = "OriginalDataset"

    existing_reviews: Set[str] = set(df_orig["review"].str.strip().tolist())

    df_gen = df_orig[df_orig["label"] == "Genuine"]
    df_fake = df_orig[df_orig["label"] == "Fake"]

    gen_count = len(df_gen)
    fake_count = len(df_fake)

    print(f"Base Dataset breakdown: {gen_count} Genuine, {fake_count} Fake (Total: {len(df_orig)})")

    gen_needed = TARGET_CLASS - gen_count
    fake_needed = TARGET_CLASS - fake_count

    print(f"Expanding: Need to generate {gen_needed} Genuine, {fake_needed} Fake reviews...")

    synthetic_records: List[Dict[str, Any]] = []

    def generate_batch(count_needed: int, label: str, rating_pool: List[int]) -> None:
        generated = 0
        attempts = 0
        max_attempts = count_needed * 20

        while generated < count_needed and attempts < max_attempts:
            attempts += 1
            cat = random.choice(CATEGORIES)
            text = generate_review_text(label, cat)

            text_cleaned = text.strip()
            if text_cleaned not in existing_reviews:
                existing_reviews.add(text_cleaned)
                rating = random.choice(rating_pool)

                synthetic_records.append({
                    "review": text_cleaned,
                    "label": label,
                    "rating": rating,
                    "category": cat,
                    "source": "Synthetic"
                })
                generated += 1

        print(f"Successfully generated {generated} unique '{label}' reviews.")

    generate_batch(gen_needed, "Genuine", [3, 4, 5, 4, 5, 4, 5, 1, 2])
    generate_batch(fake_needed, "Fake", [1, 5, 5, 5, 1, 1, 5, 2, 3, 4])

    df_synth = pd.DataFrame(synthetic_records)
    df_final = pd.concat([df_orig, df_synth], ignore_index=True)

    print(f"\nVerifying final dataset balance:")
    print(df_final["label"].value_counts())

    print("\nComputing engineered feature columns...")

    def get_avg_word_len(text: str) -> float:
        words = text.split()
        if not words:
            return 0.0
        return round(float(np.mean([len(w) for w in words])), 2)

    df_final["review_length"] = df_final["review"].apply(len)
    df_final["word_count"] = df_final["review"].apply(lambda t: len(t.split()))
    df_final["sentence_count"] = df_final["review"].apply(lambda t: len(re.split(r'[.!?]+', t)) - 1 if len(re.split(r'[.!?]+', t)) > 1 else 1)
    df_final["exclamation_count"] = df_final["review"].apply(lambda t: t.count("!"))
    df_final["capital_word_count"] = df_final["review"].apply(lambda t: sum(1 for w in t.split() if w.isupper() and len(w) > 1))
    df_final["question_mark_count"] = df_final["review"].apply(lambda t: t.count("?"))
    df_final["avg_word_length"] = df_final["review"].apply(get_avg_word_len)

    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)
    df_final = df_final.head(TARGET_TOTAL)
    print(f"Final dataset shape: {df_final.shape}")

    os.makedirs(os.path.dirname(OUTPUT_DATASET_PATH), exist_ok=True)
    print(f"Saving final dataset to {OUTPUT_DATASET_PATH}...")
    df_final.to_csv(OUTPUT_DATASET_PATH, index=False)
    print("Dataset expansion successfully completed!")


if __name__ == "__main__":
    expand_and_calculate_bonus()
