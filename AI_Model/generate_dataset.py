"""
Disruption Response Analyzer — Dataset Generator
Generates disruption_dataset.csv with 1000+ rows based on real companies.
"""
import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# COMPANY PROFILES  (real, research-grounded)
# Each entry: (name, industry, country, hq_disruption_type, base_year,
#              profile_type)  — profile drives score generation
# profile_type: "collapse"|"decline"|"stagnant"|"survive"|"thrive"|"lead"
# ─────────────────────────────────────────────
COMPANIES = [
    # ── Iconic failures ──────────────────────────────────────────────────────
    ("Kodak",            "Photography",    "USA",         "Digital",          2000, "collapse"),
    ("Blockbuster",      "Media",          "USA",         "Platform",         2000, "collapse"),
    ("Borders",          "Retail",         "USA",         "Digital",          2005, "collapse"),
    ("RadioShack",       "Electronics",    "USA",         "Digital",          2005, "collapse"),
    ("Toys R Us",        "Retail",         "USA",         "Platform",         2005, "collapse"),
    ("Sears",            "Retail",         "USA",         "Platform",         2005, "decline"),
    ("MySpace",          "Social Media",   "USA",         "Platform",         2006, "collapse"),
    ("Yahoo",            "Internet",       "USA",         "Platform",         2005, "decline"),
    ("Palm",             "Mobile",         "USA",         "Digital",          2005, "collapse"),
    ("Polaroid",         "Photography",    "USA",         "Digital",          2000, "collapse"),
    ("Circuit City",     "Electronics",    "USA",         "Digital",          2005, "collapse"),
    ("Motorola",         "Telecom",        "USA",         "Digital",          2008, "decline"),
    ("HMV",              "Music Retail",   "UK",          "Digital",          2005, "collapse"),
    ("Woolworths",       "Retail",         "UK",          "Platform",         2005, "collapse"),
    ("Tower Records",    "Music Retail",   "USA",         "Digital",          2003, "collapse"),
    # ── Telecom incumbents ────────────────────────────────────────────────────
    ("Nokia",            "Telecom",        "Finland",     "Digital",          2007, "decline"),
    ("BlackBerry",       "Mobile",         "Canada",      "Digital",          2010, "decline"),
    ("Nortel",           "Telecom",        "Canada",      "Digital",          2005, "collapse"),
    ("Sprint",           "Telecom",        "USA",         "Digital",          2010, "stagnant"),
    ("T-Mobile",         "Telecom",        "USA",         "Digital",          2010, "survive"),
    ("Vodafone",         "Telecom",        "UK",          "Digital",          2010, "stagnant"),
    ("BT Group",         "Telecom",        "UK",          "Digital",          2015, "stagnant"),
    ("Ericsson",         "Telecom",        "Sweden",      "Digital",          2015, "stagnant"),
    # ── Successful adapters ───────────────────────────────────────────────────
    ("Fujifilm",         "Photography",    "Japan",       "Digital",          2000, "thrive"),
    ("Netflix",          "Media",          "USA",         "Platform",         2007, "thrive"),
    ("Amazon",           "Retail",         "USA",         "Platform",         2005, "lead"),
    ("Apple",            "Consumer Tech",  "USA",         "Digital",          2007, "lead"),
    ("Microsoft",        "Enterprise Tech","USA",         "AI",               2014, "thrive"),
    ("IBM",              "Enterprise Tech","USA",         "AI",               2010, "survive"),
    ("Adobe",            "Software",       "USA",         "Platform",         2012, "thrive"),
    ("LEGO",             "Toys",           "Denmark",     "Digital",          2005, "thrive"),
    ("Best Buy",         "Electronics",    "USA",         "Platform",         2012, "survive"),
    ("Dominos Pizza",    "Food",           "USA",         "Digital",          2010, "thrive"),
    ("Walmart",          "Retail",         "USA",         "Platform",         2015, "survive"),
    ("Target",           "Retail",         "USA",         "Platform",         2015, "survive"),
    ("Disney",           "Media",          "USA",         "Platform",         2018, "thrive"),
    ("Nike",             "Apparel",        "USA",         "Digital",          2015, "thrive"),
    ("Starbucks",        "Food",           "USA",         "Digital",          2015, "thrive"),
    # ── Tech disruptors ───────────────────────────────────────────────────────
    ("Tesla",            "Automotive",     "USA",         "Digital",          2015, "lead"),
    ("Uber",             "Transportation", "USA",         "Platform",         2014, "lead"),
    ("Airbnb",           "Hospitality",    "USA",         "Platform",         2014, "lead"),
    ("Spotify",          "Music",          "Sweden",      "Platform",         2012, "lead"),
    ("Shopify",          "E-Commerce",     "Canada",      "Platform",         2015, "lead"),
    ("Zoom",             "Software",       "USA",         "Platform",         2019, "lead"),
    ("Stripe",           "Fintech",        "USA",         "Platform",         2016, "lead"),
    ("Slack",            "Software",       "USA",         "Platform",         2016, "lead"),
    ("OpenAI",           "AI",             "USA",         "AI",               2022, "lead"),
    ("Palantir",         "AI",             "USA",         "AI",               2020, "lead"),
    ("Snowflake",        "Cloud",          "USA",         "AI",               2020, "lead"),
    ("Twilio",           "Cloud",          "USA",         "Platform",         2017, "lead"),
    ("HubSpot",          "Software",       "USA",         "Digital",          2018, "thrive"),
    # ── Partial adapters ──────────────────────────────────────────────────────
    ("General Motors",   "Automotive",     "USA",         "Digital",          2015, "stagnant"),
    ("Ford",             "Automotive",     "USA",         "Digital",          2015, "stagnant"),
    ("General Electric", "Manufacturing",  "USA",         "IoT",              2015, "decline"),
    ("Sony",             "Consumer Tech",  "Japan",       "Digital",          2010, "stagnant"),
    ("HP",               "Enterprise Tech","USA",         "Digital",          2010, "stagnant"),
    ("Dell",             "Enterprise Tech","USA",         "Digital",          2010, "survive"),
    ("Intel",            "Semiconductors", "USA",         "AI",               2018, "stagnant"),
    ("Cisco",            "Networking",     "USA",         "Digital",          2015, "stagnant"),
    ("Oracle",           "Enterprise Tech","USA",         "Platform",         2015, "survive"),
    ("SAP",              "Enterprise Tech","Germany",     "Platform",         2015, "survive"),
    ("Siemens",          "Manufacturing",  "Germany",     "IoT",              2015, "survive"),
    ("GE Healthcare",    "Healthcare",     "USA",         "AI",               2018, "survive"),
    ("Philips",          "Healthcare",     "Netherlands", "Digital",          2015, "survive"),
    ("3M",               "Manufacturing",  "USA",         "AI",               2018, "survive"),
    ("Procter Gamble",   "FMCG",           "USA",         "Digital",          2015, "survive"),
    ("Unilever",         "FMCG",           "UK",          "Digital",          2015, "survive"),
    # ── Finance & Fintech ──────────────────────────────────────────────────────
    ("JPMorgan Chase",   "Banking",        "USA",         "Fintech",          2015, "survive"),
    ("Goldman Sachs",    "Banking",        "USA",         "Fintech",          2015, "stagnant"),
    ("PayPal",           "Fintech",        "USA",         "Platform",         2015, "thrive"),
    ("Square",           "Fintech",        "USA",         "Platform",         2017, "lead"),
    ("Ant Group",        "Fintech",        "China",       "Platform",         2017, "lead"),
    ("Paytm",            "Fintech",        "India",       "Platform",         2018, "survive"),
    ("Revolut",          "Fintech",        "UK",          "Platform",         2019, "lead"),
    ("N26",              "Fintech",        "Germany",     "Platform",         2019, "lead"),
    ("HDFC Bank",        "Banking",        "India",       "Digital",          2017, "survive"),
    ("DBS Bank",         "Banking",        "Singapore",   "Digital",          2017, "thrive"),
    # ── Emerging market tech ─────────────────────────────────────────────────
    ("Grab",             "Transportation", "Singapore",   "Platform",         2016, "lead"),
    ("Careem",           "Transportation", "UAE",         "Platform",         2016, "thrive"),
    ("MercadoLibre",     "E-Commerce",     "Argentina",   "Platform",         2017, "lead"),
    ("Jumia",            "E-Commerce",     "Nigeria",     "Platform",         2018, "stagnant"),
    ("PakWheels",        "Automotive",     "Pakistan",    "Digital",          2018, "survive"),
    ("Bazaar",           "B2B Commerce",   "Pakistan",    "Platform",         2020, "lead"),
    ("OYO",              "Hospitality",    "India",       "Platform",         2018, "stagnant"),
    ("Ola",              "Transportation", "India",       "Platform",         2017, "survive"),
    ("Flipkart",         "E-Commerce",     "India",       "Platform",         2016, "thrive"),
    ("Lazada",           "E-Commerce",     "Indonesia",   "Platform",         2017, "survive"),
    ("Tokopedia",        "E-Commerce",     "Indonesia",   "Platform",         2018, "thrive"),
    ("GoJek",            "Transportation", "Indonesia",   "Platform",         2018, "lead"),
    ("Rappi",            "Delivery",       "Colombia",    "Platform",         2019, "survive"),
    ("Tala",             "Fintech",        "Kenya",       "Platform",         2019, "thrive"),
    # ── Healthcare & Bio ─────────────────────────────────────────────────────
    ("Pfizer",           "Pharma",         "USA",         "AI",               2020, "thrive"),
    ("Johnson Johnson",  "Healthcare",     "USA",         "Digital",          2018, "survive"),
    ("Moderna",          "Pharma",         "USA",         "AI",               2020, "lead"),
    ("Teladoc",          "Healthcare",     "USA",         "Digital",          2020, "lead"),
    ("Epic Systems",     "Health IT",      "USA",         "Digital",          2018, "thrive"),
    ("Babylon Health",   "Health IT",      "UK",          "AI",               2020, "stagnant"),
    # ── Media & Entertainment ─────────────────────────────────────────────────
    ("HBO",              "Media",          "USA",         "Platform",         2018, "thrive"),
    ("Warner Bros",      "Media",          "USA",         "Platform",         2018, "stagnant"),
    ("Paramount",        "Media",          "USA",         "Platform",         2019, "stagnant"),
    ("NBC Universal",    "Media",          "USA",         "Platform",         2019, "survive"),
    ("News Corp",        "Media",          "USA",         "Digital",          2015, "decline"),
    ("BuzzFeed",         "Media",          "USA",         "Digital",          2017, "decline"),
    ("Vice Media",       "Media",          "USA",         "Digital",          2018, "decline"),
    ("Snapchat",         "Social Media",   "USA",         "Platform",         2018, "stagnant"),
    ("Twitter",          "Social Media",   "USA",         "Platform",         2018, "decline"),
    ("Pinterest",        "Social Media",   "USA",         "Platform",         2019, "survive"),
    ("TikTok",           "Social Media",   "China",       "AI",               2020, "lead"),
    ("Meta",             "Social Media",   "USA",         "AI",               2020, "thrive"),
    ("Alphabet",         "Internet",       "USA",         "AI",               2018, "lead"),
    # ── Automotive ───────────────────────────────────────────────────────────
    ("Toyota",           "Automotive",     "Japan",       "Digital",          2018, "survive"),
    ("Volkswagen",       "Automotive",     "Germany",     "Digital",          2018, "stagnant"),
    ("BMW",              "Automotive",     "Germany",     "Digital",          2018, "survive"),
    ("Rivian",           "Automotive",     "USA",         "Digital",          2021, "survive"),
    ("Lucid Motors",     "Automotive",     "USA",         "Digital",          2021, "stagnant"),
    ("BYD",              "Automotive",     "China",       "Digital",          2020, "thrive"),
    # ── Cloud & SaaS ─────────────────────────────────────────────────────────
    ("Salesforce",       "Cloud",          "USA",         "AI",               2018, "thrive"),
    ("ServiceNow",       "Cloud",          "USA",         "AI",               2019, "lead"),
    ("Workday",          "Cloud",          "USA",         "Platform",         2018, "thrive"),
    ("Databricks",       "AI",             "USA",         "AI",               2021, "lead"),
    ("Cloudflare",       "Cloud",          "USA",         "Platform",         2020, "lead"),
    ("HashiCorp",        "Cloud",          "USA",         "Platform",         2020, "thrive"),
    ("MongoDB",          "Cloud",          "USA",         "Platform",         2018, "thrive"),
    # ── Retail ───────────────────────────────────────────────────────────────
    ("IKEA",             "Retail",         "Sweden",      "Digital",          2018, "survive"),
    ("H&M",              "Retail",         "Sweden",      "Digital",          2018, "stagnant"),
    ("Zara",             "Retail",         "Spain",       "Digital",          2018, "survive"),
    ("Gap",              "Retail",         "USA",         "Digital",          2015, "decline"),
    ("JCPenney",         "Retail",         "USA",         "Platform",         2015, "decline"),
    ("Nordstrom",        "Retail",         "USA",         "Digital",          2018, "survive"),
    # ── Logistics ────────────────────────────────────────────────────────────
    ("FedEx",            "Logistics",      "USA",         "Digital",          2018, "survive"),
    ("UPS",              "Logistics",      "USA",         "Digital",          2018, "survive"),
    ("DHL",              "Logistics",      "Germany",     "Digital",          2018, "survive"),
    ("Flexport",         "Logistics",      "USA",         "Platform",         2019, "lead"),
]

# ─────────────────────────────────────────────
# Score ranges per profile
# ─────────────────────────────────────────────
PROFILE_PARAMS = {
    "collapse": dict(
        dim=(1.0, 2.2), rd=(0.2, 1.5), rev=(-25, -5),
        msc=(-20, -5), digital=(0, 10), ec=(-20, 5),
        acq=(0, 1), strategy="Ignore", outcome="Collapsed",
        readiness=(1.0, 3.5), survival=(0.02, 0.18)
    ),
    "decline": dict(
        dim=(1.5, 2.8), rd=(0.5, 2.5), rev=(-15, 2),
        msc=(-15, 0), digital=(2, 20), ec=(-10, 5),
        acq=(0, 2), strategy="Resist", outcome="Declined",
        readiness=(2.5, 4.5), survival=(0.15, 0.35)
    ),
    "stagnant": dict(
        dim=(2.0, 3.2), rd=(1.0, 4.0), rev=(-5, 8),
        msc=(-8, 5), digital=(5, 30), ec=(-5, 10),
        acq=(0, 3), strategy="Partial Adapt", outcome="Survived & Stagnant",
        readiness=(3.5, 5.5), survival=(0.35, 0.58)
    ),
    "survive": dict(
        dim=(2.8, 3.8), rd=(2.0, 6.0), rev=(3, 15),
        msc=(-3, 8), digital=(15, 45), ec=(-5, 15),
        acq=(1, 4), strategy="Partial Adapt", outcome="Survived & Stagnant",
        readiness=(5.0, 6.8), survival=(0.55, 0.72)
    ),
    "thrive": dict(
        dim=(3.5, 4.5), rd=(4.0, 10.0), rev=(10, 35),
        msc=(5, 20), digital=(30, 70), ec=(5, 25),
        acq=(2, 6), strategy="Full Pivot", outcome="Survived & Thrived",
        readiness=(6.5, 8.5), survival=(0.72, 0.90)
    ),
    "lead": dict(
        dim=(4.2, 5.0), rd=(8.0, 25.0), rev=(25, 120),
        msc=(10, 40), digital=(50, 95), ec=(10, 40),
        acq=(3, 10), strategy="Lead Disruption", outcome="Survived & Thrived",
        readiness=(8.0, 10.0), survival=(0.88, 0.99)
    ),
}

DISRUPTION_TYPES = ["Digital", "Platform", "AI", "IoT", "Regulatory", "Business Model"]
YEARS = [2000, 2005, 2008, 2010, 2012, 2015, 2017, 2018, 2019, 2020, 2021, 2022]

DIM_COLS = [
    "strategic_clarity_score", "tech_sensing_score", "innovation_process_score",
    "org_flexibility_score", "knowledge_sharing_score", "ecosystem_openness_score",
    "capability_development_score", "ethical_responsibility_score"
]

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def jitter(v, scale=0.3):
    return v + random.gauss(0, scale)

def make_row(company, industry, country, dis_type, year, profile, row_id):
    p = PROFILE_PARAMS[profile]
    lo, hi = p["dim"]

    # Dimension scores with per-dim variance
    dims = {c: round(clamp(random.uniform(lo, hi) + random.gauss(0, 0.2), 1.0, 5.0), 2)
            for c in DIM_COLS}

    # Compute readiness as weighted avg of dims, then clip to profile range
    raw = (
        dims["strategic_clarity_score"] * 0.18 +
        dims["tech_sensing_score"]       * 0.16 +
        dims["innovation_process_score"] * 0.15 +
        dims["org_flexibility_score"]    * 0.14 +
        dims["knowledge_sharing_score"]  * 0.10 +
        dims["ecosystem_openness_score"] * 0.12 +
        dims["capability_development_score"] * 0.10 +
        dims["ethical_responsibility_score"] * 0.05
    )
    # scale 1-5 → readiness range for profile
    rlo, rhi = p["readiness"]
    readiness = round(clamp(((raw - 1) / 4) * (rhi - rlo) + rlo + random.gauss(0, 0.25), 1, 10), 2)

    slo, shi = p["survival"]
    survival = round(clamp(random.uniform(slo, shi) + random.gauss(0, 0.03), 0.01, 0.99), 3)

    rd   = round(clamp(random.uniform(*p["rd"]) + random.gauss(0, 0.5), 0.1, 30.0), 2)
    revg = round(random.uniform(*p["rev"]) + random.gauss(0, 2.5), 2)
    msc  = round(random.uniform(*p["msc"]) + random.gauss(0, 1.5), 2)
    dig  = round(clamp(random.uniform(*p["digital"]) + random.gauss(0, 3), 0, 100), 2)
    ec   = round(random.uniform(*p["ec"]) + random.gauss(0, 2), 2)
    acq  = random.randint(*p["acq"])
    lc   = 1 if random.random() < (0.6 if profile in ("thrive","lead") else 0.3) else 0

    return {
        "company_name":               company,
        "year":                        year,
        "industry":                    industry,
        "country":                     country,
        "disruption_type":             dis_type,
        **dims,
        "rd_intensity":                rd,
        "revenue_growth_rate":         revg,
        "market_share_change":         msc,
        "leadership_change":           lc,
        "acquired_startups":           acq,
        "digital_revenue_pct":         dig,
        "employee_count_change":       ec,
        "disruption_response_strategy": p["strategy"],
        "outcome_label":               p["outcome"],
        "readiness_score":             readiness,
        "survival_probability":        survival,
    }

# ─────────────────────────────────────────────
# Build dataset
# ─────────────────────────────────────────────
rows = []

# Fixed anchor rows — each company gets rows for multiple time periods
for (company, industry, country, dis_type, base_year, profile) in COMPANIES:
    # Generate 4-7 temporal snapshots per company
    n_snaps = random.randint(4, 7)
    available_years = [y for y in YEARS if y >= base_year - 2]
    snap_years = sorted(random.sample(available_years, min(n_snaps, len(available_years))))

    # Profile can evolve over time (e.g., collapse companies start OK)
    profile_progression = {
        "collapse": ["survive", "stagnant", "decline", "decline", "collapse", "collapse", "collapse"],
        "decline":  ["survive", "stagnant", "stagnant", "decline", "decline", "decline"],
        "stagnant": ["survive", "survive", "stagnant", "stagnant", "stagnant"],
        "survive":  ["stagnant", "survive", "survive", "survive", "thrive"],
        "thrive":   ["survive", "survive", "thrive", "thrive", "thrive"],
        "lead":     ["survive", "thrive", "lead", "lead", "lead"],
    }

    prog = profile_progression.get(profile, [profile]*7)
    for i, yr in enumerate(snap_years):
        p = prog[min(i, len(prog)-1)]
        rows.append(make_row(company, industry, country, dis_type, yr, p, len(rows)))

# Pad to 1000+ with synthetic company variants
SYNTHETIC_INDUSTRIES = [
    ("AgriTech",     "Digital",       "India"),
    ("CleanEnergy",  "IoT",           "Germany"),
    ("EdTech",       "Platform",      "USA"),
    ("LegalTech",    "AI",            "UK"),
    ("InsurTech",    "Platform",      "USA"),
    ("PropTech",     "Digital",       "UAE"),
    ("FoodTech",     "Digital",       "USA"),
    ("Cybersecurity","AI",            "USA"),
    ("Robotics",     "IoT",           "Japan"),
    ("SpaceTech",    "Digital",       "USA"),
    ("Telehealth",   "AI",            "USA"),
    ("HR Tech",      "Platform",      "USA"),
    ("Mining",       "IoT",           "Australia"),
    ("Steel",        "IoT",           "Germany"),
    ("Print Media",  "Digital",       "UK"),
    ("Publishing",   "Digital",       "USA"),
    ("Advertising",  "Platform",      "USA"),
    ("Oil & Gas",    "Digital",       "Saudi Arabia"),
    ("Tourism",      "Platform",      "France"),
    ("Airlines",     "Digital",       "USA"),
]

SYNTH_PROFILES  = list(PROFILE_PARAMS.keys())
SYNTH_COUNTRIES = ["USA","UK","Germany","India","China","Japan","Canada","Brazil","France","Australia","UAE","Singapore"]

while len(rows) < 1100:
    ind, dis, ctry = random.choice(SYNTHETIC_INDUSTRIES)
    ctry = random.choice(SYNTH_COUNTRIES) if random.random() < 0.3 else ctry
    co_num = len(rows) // 5
    company = f"SynthCo_{co_num:04d}"
    profile = random.choice(SYNTH_PROFILES)
    yr      = random.choice(YEARS)
    rows.append(make_row(company, ind, ctry, dis, yr, profile, len(rows)))

# Shuffle and save
df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("d:/Data/Development/DRA_Model/disruption_dataset.csv", index=False)

print(f"[OK] Dataset saved: {len(df)} rows, {len(df.columns)} columns")
print(df["outcome_label"].value_counts())
print(df["disruption_response_strategy"].value_counts())
print(df.describe().round(2))
