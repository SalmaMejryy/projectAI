# career_quiz_pro_v2.py
# Version 2 PRO — ESEN Manouba Career Pathfinder
# Python 3 + Tkinter (no external libs required)
# Run: python career_quiz_pro_v2.py

import tkinter as tk
from tkinter import ttk, font, messagebox
import math
import random
from datetime import datetime

# ----------------- Reference / course file (local path) -----------------
REFERENCE_FILE_PATH = "/mnt/data/Chapitre 2- Agents Intelligents et Résolution de Problèmes.pdf"

# ----------------- Filières & Matières (fourni par l'utilisateur) ----------
MATIERES = {
    "E-Business": [
        "Big Data & Cloud", "Anglais d’affaires", "Ethique & loi des IT",
        "IT Security Fundamentals", "Programmation OO avancée (Java)",
        "Analyse de données & Data Mining", "Langage évolué (Python)",
        "Web Analytics", "Gestion de projets", "Intelligence Artificielle",
        "Introduction au Big Data & Cloud", "Intégration WEB (React)",
        "Développement Mobile (Flutter)"
    ],
    "Business Information Systems (BIS)": [
        "Stratégies d’Affaires Electroniques", "Gestion de projets SI", "Génie Logiciel",
        "Programmation OO avancée", "Digital HRM", "Développement Mobile",
        "Anglais d’affaires", "Business Intelligence", "PNS - Gestion de Carrière",
        "ERP", "Développement JEE", "Intégration des SI"
    ],
    "Business Intelligence (BI)": [
        "Introduction au Big Data & Cloud", "Gestion de projet", "Gestion de la technologie de l'information",
        "Langages de programmation évolués - BI", "Fondamentaux de la sécurité IT",
        "Techniques de prévision", "Mise en place d'un tableau de bord", "Programmation OO avancée",
        "Psychology & sociology for online media", "Conception TB et scoring",
        "Fondements de la théorie de décision", "Développement Mobile"
    ]
}

# ----------------- JOB DATABASE (tailored) --------------------------------
# Each job has tags (used for encoding), a short desc, remote/growth metrics
JOBS = [
    {"name": "Business Intelligence Developer", "tags": ["bi", "data", "dashboard", "sql"], "salary": "95-150k", "remote": 8, "growth": 9, "desc": "Créer dashboards, ETL et rapports pour la décision."},
    {"name": "Data Analyst / Data Scientist", "tags": ["data", "analytics", "python", "ml"], "salary": "90-180k", "remote": 8, "growth": 10, "desc": "Analyser données et produire insights business."},
    {"name": "Big Data Engineer / Cloud Engineer", "tags": ["bigdata", "cloud", "infrastructure"], "salary": "120-240k", "remote": 9, "growth": 10, "desc": "Gérer pipelines big data et infrastructure cloud."},
    {"name": "E-Business Manager / E-commerce Specialist", "tags": ["ebusiness", "marketing", "web"], "salary": "70-160k", "remote": 9, "growth": 8, "desc": "Piloter plateformes e-commerce et stratégie digitale."},
    {"name": "ERP Consultant / SI Consultant", "tags": ["bis", "erp", "integration"], "salary": "85-170k", "remote": 6, "growth": 8, "desc": "Intégrer ERP et systèmes d'information pour entreprises."},
    {"name": "Full-Stack / React Developer", "tags": ["web", "react", "dev"], "salary": "90-180k", "remote": 9, "growth": 9, "desc": "Développer applications web modernes (React + API)."},
    {"name": "Mobile Developer (Flutter/JEE)", "tags": ["mobile", "flutter", "jee"], "salary": "80-150k", "remote": 9, "growth": 8, "desc": "Créer applications mobiles cross-platform."},
    {"name": "Security Analyst / IT Security", "tags": ["security", "it", "defense"], "salary": "100-180k", "remote": 7, "growth": 9, "desc": "Protéger systèmes, audits et pentests."},
    {"name": "Product Manager (Tech)", "tags": ["pm", "business", "strategy", "leadership"], "salary": "100-220k", "remote": 7, "growth": 9, "desc": "Définir produit, roadmap et coordonner équipes."},
    {"name": "Cloud Solutions Architect", "tags": ["cloud", "architecture", "infrastructure"], "salary": "130-250k", "remote": 9, "growth": 10, "desc": "Architecturer solutions cloud scalables."},
    {"name": "Data Engineer / ETL Developer", "tags": ["data", "etl", "pipeline"], "salary": "100-200k", "remote": 8, "growth": 9, "desc": "Construire pipelines, ingestion et transformation de données."},
]

# ----------------- Utility: Cosine similarity & vector helpers ----------------
def dot(u, v):
    return sum(uu * vv for uu, vv in zip(u, v))

def norm(u):
    return math.sqrt(sum(uu * uu for uu in u))

def cosine_similarity(u, v):
    nu = norm(u)
    nv = norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    return dot(u, v) / (nu * nv)

# ----------------- Simple KMeans (no external libs) -------------------------
def kmeans(job_vectors, k=3, max_iter=50):
    # job_vectors: list of vectors
    # returns centroids, assignments
    n = len(job_vectors)
    if n == 0:
        return [], []
    dim = len(job_vectors[0])
    # init centroids: pick k random jobs
    centroids = [job_vectors[i] for i in random.sample(range(n), min(k, n))]
    assignments = [0] * n
    for it in range(max_iter):
        moved = False
        # assign step: use cosine (higher is better) -> we want nearest in angle, so maximize cosine
        for i, v in enumerate(job_vectors):
            best = 0
            best_c = 0
            for c_idx, c in enumerate(centroids):
                sim = cosine_similarity(v, c)
                if c_idx == 0 or sim > best:
                    best = sim
                    best_c = c_idx
            if assignments[i] != best_c:
                assignments[i] = best_c
                moved = True
        # update centroids: mean of assigned vectors
        new_centroids = []
        for c_idx in range(len(centroids)):
            assigned = [job_vectors[i] for i, a in enumerate(assignments) if a == c_idx]
            if not assigned:
                # reinit centroid randomly
                new_centroids.append(job_vectors[random.randrange(n)])
            else:
                mean = [sum(vec[d] for vec in assigned) / len(assigned) for d in range(dim)]
                new_centroids.append(mean)
        centroids = new_centroids
        if not moved:
            break
    return centroids, assignments

# ----------------- Encoding logic: make user vector ~20 dims -----------------
# Dimensions (example order):
# [tech_dev, data_ml, cloud_bigdata, web_dev, mobile_dev, security, design_ux,
#  leadership, entrepreneurship, analytics_business, sql_reporting, pm_skills,
#  remote_pref, money_drive, stability_pref, iq_level, risk_tolerance, learn_by_doing,
#  teamwork_pref, research_pref]
VECTOR_DIM = 20

def zero_vector():
    return [0.0] * VECTOR_DIM

def encode_user_profile(filiere, chosen_subjects, answers):
    v = zero_vector()
    # quick keyword mapping from subjects -> features
    subj_text = " ".join(chosen_subjects).lower()
    # tech & dev
    if any(k in subj_text for k in ["react", "web", "development", "j e e".replace(" ", ""), "jEE".lower()]) or filiere == "E-Business":
        v[0] += 0.9  # web/dev leaning
        v[3] += 0.6
    if any(k in subj_text for k in ["python", "program", "programmation", "python"]):
        v[0] += 0.6
        v[1] += 0.6
    if any(k in subj_text for k in ["data", "data mining", "analyse", "analytics", "tableau", "dashboard"]):
        v[1] += 1.0
        v[9] += 0.7
        v[10] += 0.6
    if any(k in subj_text for k in ["big data", "cloud", "spark", "hadoop"]):
        v[2] += 1.0
    if any(k in subj_text for k in ["mobile", "flutter"]):
        v[4] += 1.0
    if any(k in subj_text for k in ["security", "sécurité", "it security"]):
        v[5] += 1.0
    if any(k in subj_text for k in ["design", "ux", "ui"]):
        v[6] += 1.0
    if any(k in subj_text for k in ["erp", "integration", "si", "pns"]):
        v[11] += 0.8
        v[8] += 0.5  # business-integration leaning
    # filiere biases
    if filiere == "Business Intelligence (BI)":
        v[1] += 0.8
        v[10] += 0.4
    if filiere == "Business Information Systems (BIS)":
        v[11] += 0.8
    if filiere == "E-Business":
        v[3] += 0.6
        v[9] += 0.5
    # answers are more precise: map each of the 10 questions
    # answers: a dict with keys: passion, lifestyle, tech_comfort, motivation, learning_style,
    # problem_solving, risk, work_pref, long_term_goal (we named earlier)
    passion = answers.get("passion", "")
    if "AI" in passion or "AI" in passion.upper() or "data" in passion.lower():
        v[1] += 0.8
    if "building" in passion.lower() or "building ai" in passion.lower() or "building things" in passion.lower():
        v[0] += 0.8
    if "creating" in passion.lower() or "design" in passion.lower():
        v[6] += 0.8
    tech_comfort = answers.get("tech_comfort", "")
    if "Strong coding" in tech_comfort or "Strong" in tech_comfort:
        v[0] += 0.8
    if "analytical tools" in tech_comfort.lower():
        v[9] += 0.6
        v[10] += 0.6
    motivation = answers.get("motivation", "")
    if "High salary" in motivation:
        v[13] += 1.0
    if "Remote" in motivation:
        v[12] += 1.0
    if "Startup" in motivation or "own startup" in motivation or "Be my own" in motivation:
        v[8] += 1.0
    learning = answers.get("learning_style", "")
    if "building projects" in learning.lower() or "experimenting" in learning.lower():
        v[17] += 1.0
    problem = answers.get("problem_solving", "")
    if "complex technical" in problem.lower():
        v[15] += 1.0  # iq-like dimension
    if "structured problems" in problem.lower():
        v[11] += 0.5
    risk = answers.get("risk", "")
    if "High" in risk:
        v[16] += 1.0
    if "Low" in risk:
        v[14] += 1.0  # stability preference
    work_pref = answers.get("work_pref", "")
    if "teamwork" in work_pref.lower():
        v[18] += 1.0
    if "research" in work_pref.lower():
        v[19] += 1.0
    long_goal = answers.get("long_term_goal", "")
    if "specialist" in long_goal.lower():
        v[1] += 0.6
    if "manager" in long_goal.lower():
        v[7] += 0.9
    # Normalize small values to between 0 and 1
    v = [min(1.0, max(0.0, x)) for x in v]
    return v

def encode_job_vector(job):
    # map job tags to same VECTOR_DIM
    v = zero_vector()
    tags = " ".join(job.get("tags", [])).lower()
    name = job.get("name", "").lower()
    desc = job.get("desc", "").lower()
    if any(t in tags for t in ["dev", "web", "react", "java", "jee"]):
        v[0] += 0.9
        v[3] += 0.8
    if any(t in tags for t in ["data", "analytics", "ml", "etl", "dashboard"]):
        v[1] += 1.0
        v[9] += 0.8
        v[10] += 0.6
    if any(t in tags for t in ["bigdata", "cloud", "infrastructure"]):
        v[2] += 1.0
    if any(t in tags for t in ["mobile", "flutter", "android", "ios"]):
        v[4] += 1.0
    if "security" in tags:
        v[5] += 1.0
    if any(x in name or x in desc for x in ["ux", "ui", "design"]):
        v[6] += 1.0
    if "leadership" in tags or "pm" in tags:
        v[7] += 0.9
    if "ebusiness" in tags or "e-commerce" in tags or "marketing" in tags:
        v[8] += 0.8
    if "bi" in tags or "dashboard" in tags or "sql" in tags:
        v[9] += 1.0
    if "sql" in tags or "etl" in tags:
        v[10] += 0.9
    if "erp" in tags or "integration" in tags:
        v[11] += 0.9
    # remote / salary reflected by single dims (13 remote preference and 14 money/stability)
    if job.get("remote", 0) >= 8:
        v[12] += 1.0
    # salary influence
    if any(s in job.get("salary","").lower() for s in ["150", "200", "250", "300", "500", "+"]):
        v[13] += 1.0
    # growth and challenge mapped to iq-like dim
    if job.get("growth", 0) >= 9:
        v[15] += 0.8
    # risks
    if "startup" in tags:
        v[16] += 1.0
    # teamwork vs research
    if "research" in desc:
        v[19] += 0.8
    # clamp 0..1
    v = [min(1.0, x) for x in v]
    return v

# Precompute job vectors
JOB_VECTORS = [encode_job_vector(job) for job in JOBS]

# ----------------- Tkinter UI: Version PRO ---------------------------------
class CareerQuizPro:
    def __init__(self, root):
        self.root = root
        self.root.title("ESEN Manouba — Career Pathfinder PRO")
        self.root.geometry("1000x720")
        self.root.configure(bg="#0c1222")
        self.root.resizable(False, False)

        # fonts
        self.title_font = font.Font(family="Segoe UI", size=22, weight="bold")
        self.h1 = font.Font(family="Segoe UI", size=13, weight="bold")
        self.normal = font.Font(family="Segoe UI", size=11)

        # state
        self.filiere = tk.StringVar()
        self.subject_vars = {}
        self.answers = {}  # will store answers for keys
        # initialize answer keys for the 10 questions
        self.answer_keys = [
            "passion", "tech_comfort", "motivation", "learning_style",
            "problem_solving", "risk", "work_pref", "long_term_goal",
            # plus we keep the "filiere" and subjects separately
        ]
        for k in self.answer_keys:
            self.answers[k] = tk.StringVar()

        self.page_index = 0
        self.frames = []

        # progress
        self.progress = ttk.Progressbar(self.root, mode="determinate", length=920)
        self.progress.place(x=30, y=18)
        self.progress['value'] = 0

        # create UI pages
        self.create_pages()
        self.show_page(0)

    def style_button(self, btn, bg="#00cc99", fg="black", hover="#2ee6b5"):
        btn.configure(bg=bg, fg=fg, activebackground=hover, relief="flat", bd=0, font=self.h1, cursor="hand2")
        btn.bind("<Enter>", lambda e: btn.configure(bg=hover))
        btn.bind("<Leave>", lambda e: btn.configure(bg=bg))

    def create_pages(self):
        # Page 0: Welcome
        p0 = tk.Frame(self.root, bg="#0c1222")
        tk.Label(p0, text="ESEN Manouba — Career Pathfinder PRO", fg="#00ffcc", bg="#0c1222", font=self.title_font).pack(pady=20)
        tk.Label(p0, text="Répondez aux 10 questions précises. Le moteur AI (KMeans + Cosine) vous recommandera des métiers et mini-projets adaptés.", fg="#dfffe6", bg="#0c1222", font=self.normal).pack(pady=6)
        tk.Label(p0, text="Référence du cours: " + REFERENCE_FILE_PATH, fg="#bceee0", bg="#0c1222", font=("Segoe UI", 9)).pack(pady=8)
        start_btn = tk.Button(p0, text="Commencer →", command=self.next_page)
        self.style_button(start_btn)
        start_btn.pack(pady=30)
        self.frames.append(p0)

        # Page 1: Filiere selection
        p1 = tk.Frame(self.root, bg="#071022")
        tk.Label(p1, text="1) Sélectionnez votre filière ESEN Manouba :", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=16)
        for f in MATIERES.keys():
            rb = tk.Radiobutton(p1, text=f, variable=self.filiere, value=f, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=120, pady=6)
        nxt = tk.Button(p1, text="Suivant →", command=self.next_page)
        self.style_button(nxt)
        nxt.pack(pady=20)
        self.frames.append(p1)

        # Page 2: Subjects dynamic
        p2 = tk.Frame(self.root, bg="#071022")
        tk.Label(p2, text="2) Choisissez vos matières préférées (multi-select) :", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        self.subject_container = tk.Frame(p2, bg="#071022")
        self.subject_container.pack(fill="both", expand=True, padx=20, pady=8)
        btn2 = tk.Button(p2, text="Suivant →", command=self.next_page)
        self.style_button(btn2)
        btn2.pack(pady=12)
        self.frames.append(p2)

        # Page 3: passion (which type of work you enjoy)
        p3 = tk.Frame(self.root, bg="#071022")
        tk.Label(p3, text="3) What type of work EXCITES you the most? (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = [
            "I enjoy solving analytical and logical problems",
            "I love building things (websites, apps, features)",
            "I like working with data, numbers, and KPIs",
            "I prefer managing people and coordinating tasks",
            "I like understanding how systems connect together",
            "I enjoy creative design and user experience"
        ]
        var = self.answers["passion"]
        for o in opts:
            rb = tk.Radiobutton(p3, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p3, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p3)

        # Page 4: technical comfort
        p4 = tk.Frame(self.root, bg="#071022")
        tk.Label(p4, text="4) What is your TECHNICAL comfort level? (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = [
            "Strong coding skills",
            "Basic coding but good understanding of systems",
            "Better at business/strategy than technical work",
            "Very comfortable with analytical tools (Excel, PowerBI, SQL)",
            "Creative tools (Figma, Canva, UI design)"
        ]
        var = self.answers["tech_comfort"]
        for o in opts:
            rb = tk.Radiobutton(p4, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p4, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p4)

        # Page 5: motivation driver
        p5 = tk.Frame(self.root, bg="#071022")
        tk.Label(p5, text="5) What is your MAIN motivation? (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = [
            "High salary",
            "Job stability",
            "Remote work freedom",
            "Building my own startup",
            "Innovating and learning new technologies",
            "Working with big companies / prestige"
        ]
        var = self.answers["motivation"]
        for o in opts:
            rb = tk.Radiobutton(p5, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p5, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p5)

        # Page 6: learning style
        p6 = tk.Frame(self.root, bg="#071022")
        tk.Label(p6, text="6) How do you learn best? (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = [
            "I learn by building projects",
            "I learn by watching tutorials",
            "I learn by reading and analyzing",
            "I learn by teamwork",
            "I learn by experimenting and trying things"
        ]
        var = self.answers["learning_style"]
        for o in opts:
            rb = tk.Radiobutton(p6, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p6, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p6)

        # Page 7: problem solving
        p7 = tk.Frame(self.root, bg="#071022")
        tk.Label(p7, text="7) Problem solving preference (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = [
            "I enjoy complex technical challenges",
            "I prefer structured problems with clear steps",
            "I solve problems fast but I dislike complexity",
            "I prefer conceptual/business problems not technical ones"
        ]
        var = self.answers["problem_solving"]
        for o in opts:
            rb = tk.Radiobutton(p7, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p7, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p7)

        # Page 8: risk tolerance
        p8 = tk.Frame(self.root, bg="#071022")
        tk.Label(p8, text="8) Risk tolerance (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = ["I can take big risks (startup mindset)", "Moderate risk depending on context", "I prefer stable jobs with predictable tasks"]
        var = self.answers["risk"]
        for o in opts:
            rb = tk.Radiobutton(p8, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p8, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p8)

        # Page 9: working environment preference
        p9 = tk.Frame(self.root, bg="#071022")
        tk.Label(p9, text="9) Working environment preference (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = ["Teamwork in large organizations", "Small fast-paced tech startups", "Freelance / Remote", "Government / stable structure", "Corporate business roles"]
        var = self.answers["work_pref"]
        for o in opts:
            rb = tk.Radiobutton(p9, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        tk.Button(p9, text="Suivant →", command=self.next_page, padx=12, pady=6, bg="#00cc99").pack(pady=12)
        self.frames.append(p9)

        # Page 10: long term goal
        p10 = tk.Frame(self.root, bg="#071022")
        tk.Label(p10, text="10) Long-term career goal (choose one)", fg="#9fffe0", bg="#071022", font=self.h1).pack(pady=12)
        opts = ["Become a specialist (data, dev, cloud…)", "Become a manager (lead teams)", "Create my own company", "Work abroad", "Become a researcher/academic"]
        var = self.answers["long_term_goal"]
        for o in opts:
            rb = tk.Radiobutton(p10, text=o, variable=var, value=o, fg="#e6fff7", bg="#071022", font=self.normal, selectcolor="#071022", anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=100, pady=6)
        submit = tk.Button(p10, text="Voir mes recommandations →", command=self.next_page, padx=12, pady=6, bg="#007acc")
        self.style_button(submit, bg="#007acc", hover="#1097ff", fg="white")
        submit.pack(pady=12)
        self.frames.append(p10)

        # Results page
        pres = tk.Frame(self.root, bg="#071022")
        tk.Label(pres, text="Résultats — ESEN Manouba (AI PRO)", fg="#00ffcc", bg="#071022", font=self.title_font).pack(pady=8)
        info = tk.Label(pres, text="Top recommandations (KMeans cluster + Cosine similarity). Suggestions de mini-projets & modules à approfondir.", fg="#dfffe6", bg="#071022", font=self.normal)
        info.pack(pady=6)
        self.results_box = tk.Text(pres, wrap="word", font=self.normal, bg="#071022", fg="#eafff0", bd=0, padx=12, pady=12)
        self.results_box.pack(fill="both", expand=True, padx=18, pady=10)
        btn_frame = tk.Frame(pres, bg="#071022")
        btn_frame.pack(pady=8)
        restart = tk.Button(btn_frame, text="Redémarrer", command=self.restart)
        self.style_button(restart, bg="#ff6b81", hover="#ff8aa0", fg="white")
        restart.pack(side="left", padx=8)
        save_btn = tk.Button(btn_frame, text="Copier Résultats", command=self.copy_results)
        self.style_button(save_btn, bg="#00cc99", hover="#2ee6b5", fg="black")
        save_btn.pack(side="left", padx=8)
        self.frames.append(pres)

    # --------------- Navigation & UI helpers --------------------
    def show_page(self, idx):
        for f in self.frames:
            f.place_forget()
        frame = self.frames[idx]
        frame.place(x=30, y=40, width=940, height=650)
        self.page_index = idx
        self.progress['value'] = (idx / (len(self.frames)-1)) * 100

    def next_page(self):
        # validations per page
        if self.page_index == 0:
            self.page_index += 1
            self.show_page(self.page_index)
            return
        # if we are on filiere selection (page 1)
        if self.page_index == 1:
            if not self.filiere.get():
                messagebox.showwarning("Choix requis", "Veuillez choisir votre filière.")
                return
            # build subjects dynamically
            self.build_subjects()
            self.page_index += 1
            self.show_page(self.page_index)
            return
        # if on subjects page ensure at least 1 subject (optional but recommended)
        if self.page_index == 2:
            # proceed without forcing selection (optional)
            self.page_index += 1
            self.show_page(self.page_index)
            return
        # for question pages (3..12) ensure answer selected
        if 3 <= self.page_index <= 11:
            key_idx = self.page_index - 3
            if key_idx < len(self.answer_keys):
                key = self.answer_keys[key_idx]
                if not self.answers[key].get():
                    messagebox.showwarning("Réponse requise", "Veuillez répondre avant de continuer.")
                    return
        # if last question should compute results
        if self.page_index == len(self.frames) - 2:
            # compute results then show last page
            self.compute_and_show_results()
            self.page_index += 1
            self.show_page(self.page_index)
            return
        # default advance
        self.page_index += 1
        if self.page_index >= len(self.frames):
            self.page_index = len(self.frames) - 1
        self.show_page(self.page_index)

    def build_subjects(self):
        # clear container
        for w in self.subject_container.winfo_children():
            w.destroy()
        self.subject_vars = {}
        fil = self.filiere.get()
        subjects = MATIERES.get(fil, [])
        tk.Label(self.subject_container, text=f"Filière: {fil}", fg="#cfeee8", bg="#071022", font=self.h1).pack(anchor="w", padx=8, pady=4)
        # two columns grid
        left = tk.Frame(self.subject_container, bg="#071022")
        right = tk.Frame(self.subject_container, bg="#071022")
        left.pack(side="left", fill="both", expand=True, padx=8)
        right.pack(side="right", fill="both", expand=True, padx=8)
        for i, s in enumerate(subjects):
            var = tk.IntVar()
            self.subject_vars[s] = var
            cb = tk.Checkbutton(left if i%2==0 else right, text=s, variable=var, bg="#071022", fg="#e6fff7", selectcolor="#071022", anchor="w", cursor="hand2")
            cb.pack(fill="x", pady=4, padx=6)

    # ------------- Results computation (KMeans + Cosine) -----------------
    def compute_and_show_results(self):
        filiere = self.filiere.get()
        chosen_subjects = [s for s,v in self.subject_vars.items() if v.get() == 1]
        answers_simple = {k: self.answers[k].get() for k in self.answer_keys}

        # encode user vector
        user_vec = encode_user_profile(filiere, chosen_subjects, answers_simple)

        # KMeans on JOB_VECTORS (precomputed)
        k = 3  # clusters: tech / data / business (approx)
        centroids, assignments = kmeans(JOB_VECTORS, k=k, max_iter=60)

        # find user's best cluster: compute similarity to each centroid
        centroid_sims = [cosine_similarity(user_vec, c) for c in centroids]
        best_cluster = centroid_sims.index(max(centroid_sims))

        # compute cosine similarity of user to jobs (but prefer jobs in best_cluster)
        job_scores = []
        for i, job in enumerate(JOBS):
            vec = JOB_VECTORS[i]
            sim = cosine_similarity(user_vec, vec)  # 0..1
            # boost if job is in same cluster
            cluster_boost = 0.12 if assignments[i] == best_cluster else 0.0
            # small bonus if filiere tag matches
            filiere_boost = 0.0
            if filiere == "E-Business" and "ebusiness" in " ".join(job.get("tags", [])).lower():
                filiere_boost += 0.08
            if filiere == "Business Intelligence (BI)" and ("bi" in " ".join(job.get("tags", [])).lower() or "data" in " ".join(job.get("tags", [])).lower()):
                filiere_boost += 0.10
            if filiere == "Business Information Systems (BIS)" and ("erp" in " ".join(job.get("tags", [])).lower() or "integration" in " ".join(job.get("tags", [])).lower()):
                filiere_boost += 0.09
            # subject-based tiny boost: for each chosen subject that matches job tags/desc
            subj_boost = 0.0
            subj_lower = " ".join(chosen_subjects).lower()
            if any(x in subj_lower for x in ["data", "analytics", "tableau", "dashboard"]) and any(t in job.get("tags", []) for t in ["data","dashboard","etl"]):
                subj_boost += 0.06
            if "cloud" in subj_lower and any(t in job.get("tags", []) for t in ["cloud","bigdata","infrastructure"]):
                subj_boost += 0.07
            if any(x in subj_lower for x in ["react","web","dev","j ee","jee"]) and any(t in job.get("tags", []) for t in ["web","react","dev"]):
                subj_boost += 0.06
            # final score (scale 0..100)
            total_sim = sim + cluster_boost + filiere_boost + subj_boost
            score = max(0.0, min(1.0, total_sim)) * 100
            job_scores.append((job, score, assignments[i]))
        # sort by score
        job_scores.sort(key=lambda x: x[1], reverse=True)
        top5 = job_scores[:5]

        # build results text
        self.results_box.delete("1.0", "end")
        header = f"Résultats PRO — {filiere}   ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n\n"
        self.results_box.insert("end", header)
        self.results_box.insert("end", "Matières choisies: " + (", ".join(chosen_subjects) if chosen_subjects else "Aucune") + "\n\n")
        self.results_box.insert("end", f"Cluster utilisateur détecté: {best_cluster} (0..{k-1})  — similarités aux centroids: {', '.join(f'{s:.2f}' for s in centroid_sims)}\n\n")
        for idx, (job, score, cluster) in enumerate(top5, start=1):
            block = f"{idx}. {job['name']}  — Score: {score:.1f}/100  (cluster {cluster})\n   {job['desc']}\n   Salaire estimé: {job['salary']}  | Remote: {job['remote']}/10  Growth: {job['growth']}/10\n\n"
            self.results_box.insert("end", block)

        # suggestions & mini-projects based on chosen subjects & answers
        suggestions = "\nSuggestions de mini-projets & modules à approfondir:\n"
        if any("big" in s.lower() for s in chosen_subjects) or any("big" in s.lower() for s in chosen_subjects):
            suggestions += "- Pipeline Big Data + Dashboard (Spark / Airflow / PowerBI)\n"
        if any("intelligence" in s.lower() or "data" in s.lower() or "machine" in s.lower() for s in chosen_subjects):
            suggestions += "- Projet ML: classification/regression simple (scikit-learn) + rapport\n"
        if any("react" in s.lower() or "web" in s.lower() for s in chosen_subjects):
            suggestions += "- Application Web (React) + API (Flask/Django) + authentification\n"
        if any("erp" in s.lower() or "integration" in s.lower() for s in chosen_subjects):
            suggestions += "- Mini-projet intégration: ERP simulé + API connector\n"
        if any("security" in s.lower() for s in chosen_subjects):
            suggestions += "- Mini-audit de sécurité: tests basiques + rapport de vulnérabilités\n"
        if suggestions.strip() == "Suggestions de mini-projets & modules à approfondir:":
            suggestions += "- Suivre des projets pratiques selon votre préférence (web, data, mobile...)\n"

        # tailored learning path (short)
        learning_path = "\nParcours recommandé (3 étapes rapides):\n"
        # simple heuristics to propose path
        top_job_tag_summary = top5[0][0]['tags'] if top5 else []
        if any(t in top_job_tag_summary for t in ["data","dashboard","etl","ml"]):
            learning_path += "- 1) Maîtriser SQL + Python (pandas)  2) Apprendre visualisation (PowerBI/Tableau) 3) Mini-projet: Dashboard BI\n"
        elif any(t in top_job_tag_summary for t in ["web","react","dev"]):
            learning_path += "- 1) HTML/CSS/JS basics 2) React + REST API backend 3) Mini-projet: SPA + backend\n"
        elif any(t in top_job_tag_summary for t in ["cloud","bigdata","infrastructure"]):
            learning_path += "- 1) Concepts Cloud (AWS/Azure) 2) Data pipelines 3) Mini-projet: déployer pipeline sur cloud\n"
        else:
            learning_path += "- 1) Consolider compétences fondamentales 2) Choisir mini-projet 3) Construire portfolio\n"

        self.results_box.insert("end", suggestions)
        self.results_box.insert("end", learning_path)
        self.progress['value'] = 100

        # keep last results text for clipboard copy
        self.last_results_text = self.results_box.get("1.0", "end")

    def compute_and_show_results_deprecated(self):
        # kept for reference if needed
        pass

    def copy_results(self):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.results_box.get("1.0", "end"))
            messagebox.showinfo("Copied", "Les résultats ont été copiés dans le presse-papiers.")
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de copier: {e}")

    def restart(self):
        self.filiere.set("")
        for v in self.subject_vars.values():
            v.set(0)
        for k in self.answer_keys:
            self.answers[k].set("")
        self.page_index = 0
        self.progress['value'] = 0
        self.show_page(0)

# ----------------- Run the app -----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = CareerQuizPro(root)
    root.mainloop()
