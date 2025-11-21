# career_quiz_pro_ui_c.py
# ESEN Manouba — Career Pathfinder PRO (Design C: Business Blue Professional)
# Python 3 + Tkinter (no external libs)
# Run: python career_quiz_pro_ui_c.py

import tkinter as tk
from tkinter import ttk, font, messagebox
import math, random
from datetime import datetime

# ---------------- reference file uploaded (local path) ----------------
REFERENCE_FILE_PATH = "/mnt/data/Chapitre 2- Agents Intelligents et Résolution de Problèmes.pdf"

# ---------------- constants / data (matières + jobs) -------------------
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

# ---------------- utility: vector & similarity (unchanged AI core) ----------
VECTOR_DIM = 20

def zero_vector(): return [0.0]*VECTOR_DIM
def dot(u,v): return sum(uu*vv for uu,vv in zip(u,v))
def norm(u): return math.sqrt(sum(uu*uu for uu in u))
def cosine_similarity(u,v):
    nu = norm(u); nv = norm(v)
    if nu == 0 or nv == 0: return 0.0
    return dot(u,v)/(nu*nv)

# minimal kmeans (cosine-based)
def kmeans(vectors, k=3, max_iter=50):
    n = len(vectors)
    if n == 0: return [], []
    dim = len(vectors[0])
    centroids = [vectors[i] for i in random.sample(range(n), min(k,n))]
    assignments = [0]*n
    for it in range(max_iter):
        moved=False
        for i,v in enumerate(vectors):
            best_idx = 0; best_sim = None
            for ci,c in enumerate(centroids):
                sim = cosine_similarity(v,c)
                if best_sim is None or sim>best_sim:
                    best_sim = sim; best_idx = ci
            if assignments[i]!=best_idx:
                assignments[i]=best_idx; moved=True
        new_centroids=[]
        for ci in range(len(centroids)):
            assigned = [vectors[i] for i,a in enumerate(assignments) if a==ci]
            if not assigned:
                new_centroids.append(vectors[random.randrange(n)])
            else:
                mean = [sum(vec[d] for vec in assigned)/len(assigned) for d in range(dim)]
                new_centroids.append(mean)
        centroids = new_centroids
        if not moved: break
    return centroids, assignments

# ---------------- encoding user/job (kept from v2) -----------------------
def encode_user_profile(filiere, chosen_subjects, answers):
    v = zero_vector()
    subj_text = " ".join(chosen_subjects).lower()
    # simple keyword->features mappings (same as version 2)
    if any(k in subj_text for k in ["react","web","development","j e e".replace(" ",""), "jee"]):
        v[0]+=0.9; v[3]+=0.6
    if any(k in subj_text for k in ["python","programmation","langage"]):
        v[0]+=0.6; v[1]+=0.6
    if any(k in subj_text for k in ["data","data mining","analyse","analytics","tableau","dashboard"]):
        v[1]+=1.0; v[9]+=0.7; v[10]+=0.6
    if any(k in subj_text for k in ["big data","cloud"]):
        v[2]+=1.0
    if any(k in subj_text for k in ["mobile","flutter"]):
        v[4]+=1.0
    if any(k in subj_text for k in ["security","sécurité"]):
        v[5]+=1.0
    if any(k in subj_text for k in ["design","ux","ui"]):
        v[6]+=1.0
    if any(k in subj_text for k in ["erp","integration","si"]):
        v[11]+=0.8; v[8]+=0.5
    if filiere=="Business Intelligence (BI)": v[1]+=0.8; v[10]+=0.4
    if filiere=="Business Information Systems (BIS)": v[11]+=0.8
    if filiere=="E-Business": v[3]+=0.6; v[9]+=0.5

    passion = answers.get("passion","")
    if "AI" in passion or "data" in passion.lower(): v[1]+=0.8
    if "building" in passion.lower(): v[0]+=0.8
    if "creating" in passion.lower() or "design" in passion.lower(): v[6]+=0.8
    tech_comfort = answers.get("tech_comfort","")
    if "Strong coding" in tech_comfort: v[0]+=0.8
    if "analytical" in tech_comfort.lower(): v[9]+=0.6; v[10]+=0.6
    motivation = answers.get("motivation","")
    if "High salary" in motivation: v[13]+=1.0
    if "Remote" in motivation: v[12]+=1.0
    if "startup" in motivation.lower() or "own" in motivation.lower(): v[8]+=1.0
    learning = answers.get("learning_style","")
    if "building projects" in learning.lower() or "experimenting" in learning.lower(): v[17]+=1.0
    problem = answers.get("problem_solving","")
    if "complex technical" in problem.lower(): v[15]+=1.0
    if "structured problems" in problem.lower(): v[11]+=0.5
    risk = answers.get("risk","")
    if "High" in risk: v[16]+=1.0
    if "Low" in risk: v[14]+=1.0
    work_pref = answers.get("work_pref","")
    if "teamwork" in work_pref.lower(): v[18]+=1.0
    if "research" in work_pref.lower(): v[19]+=1.0
    long_goal = answers.get("long_term_goal","")
    if "specialist" in long_goal.lower(): v[1]+=0.6
    if "manager" in long_goal.lower(): v[7]+=0.9
    # clamp 0..1
    v = [min(1.0,max(0.0,x)) for x in v]
    return v

def encode_job_vector(job):
    v=zero_vector()
    tags=" ".join(job.get("tags",[])).lower()
    name=job.get("name","").lower(); desc=job.get("desc","").lower()
    if any(t in tags for t in ["dev","web","react","java","jee"]):
        v[0]+=0.9; v[3]+=0.8
    if any(t in tags for t in ["data","analytics","ml","etl","dashboard"]):
        v[1]+=1.0; v[9]+=0.8; v[10]+=0.6
    if any(t in tags for t in ["bigdata","cloud","infrastructure"]): v[2]+=1.0
    if any(t in tags for t in ["mobile","flutter"]): v[4]+=1.0
    if "security" in tags: v[5]+=1.0
    if any(x in name or x in desc for x in ["ux","ui","design"]): v[6]+=1.0
    if "leadership" in tags or "pm" in tags: v[7]+=0.9
    if "ebusiness" in tags or "e-commerce" in tags or "marketing" in tags: v[8]+=0.8
    if "bi" in tags or "dashboard" in tags or "sql" in tags: v[9]+=1.0
    if "sql" in tags or "etl" in tags: v[10]+=0.9
    if "erp" in tags or "integration" in tags: v[11]+=0.9
    if job.get("remote",0)>=8: v[12]+=1.0
    if any(s in job.get("salary","").lower() for s in ["150","200","250","300","500","+"]): v[13]+=1.0
    if job.get("growth",0)>=9: v[15]+=0.8
    if "startup" in tags: v[16]+=1.0
    if "research" in desc: v[19]+=0.8
    v=[min(1.0,x) for x in v]
    return v

JOB_VECTORS = [encode_job_vector(job) for job in JOBS]

# ------------------ UI: Business Blue Professional styling ------------------
class ProUI:
    def __init__(self, root):
        self.root=root
        self.root.title("ESEN Career Pathfinder — PRO (Business Blue)")
        self.root.geometry("1100x760")
        self.root.configure(bg="#0b2136")  # deep blue background
        self.root.resizable(False, False)

        # fonts
        self.title_font = font.Font(family="Segoe UI", size=22, weight="bold")
        self.h1 = font.Font(family="Segoe UI", size=13, weight="bold")
        self.h2 = font.Font(family="Segoe UI", size=11, weight="bold")
        self.normal = font.Font(family="Segoe UI", size=11)

        # state
        self.filiere=tk.StringVar()
        self.subject_vars={}
        self.answers={}
        self.answer_keys=["passion","tech_comfort","motivation","learning_style","problem_solving","risk","work_pref","long_term_goal"]
        for k in self.answer_keys: self.answers[k]=tk.StringVar()

        self.page_index=0; self.frames=[]
        # top bar (header + progress)
        self.header_frame = tk.Frame(self.root, bg="#082233", height=90)
        self.header_frame.place(x=0,y=0,relwidth=1)
        tk.Label(self.header_frame, text="ESEN Manouba — Career Pathfinder PRO", bg="#082233", fg="#bff2ee", font=self.title_font).place(x=30,y=14)
        tk.Label(self.header_frame, text="AI-Guided Decisions for Your Career Path", bg="#082233", fg="#9bd9d6", font=self.h2).place(x=32,y=48)
        self.progress = ttk.Progressbar(self.root, mode="determinate", length=980)
        self.progress.place(x=60,y=102)
        self.progress['value']=0

        # container for content (card look)
        self.content = tk.Frame(self.root, bg="#0d2b3f", bd=0)
        self.content.place(x=60,y=130,width=980,height=590)

        self.create_pages()
        self.show_page(0)

    def style_btn(self, btn, bg="#0aa0d6", fg="white", hover="#1ec1f2"):
        btn.configure(bg=bg, fg=fg, relief="flat", bd=0, font=self.h2, activebackground=hover, cursor="hand2")
        btn.bind("<Enter>", lambda e: btn.configure(bg=hover))
        btn.bind("<Leave>", lambda e: btn.configure(bg=bg))

    def create_pages(self):
        # page 0 welcome
        p0 = tk.Frame(self.content, bg="#0d2b3f")
        tk.Label(p0, text="Welcome to ESEN Career Pathfinde", bg="#0d2b3f", fg="#e8fbf9", font=self.title_font).pack(pady=18)
        start = tk.Button(p0, text="Start →", padx=18, pady=8, command=self.next_page)
        self.style_btn(start, bg="#00a2e8", hover="#2fbaf0")
        start.pack(pady=26)
        self.frames.append(p0)

        # page 1 filiere
        p1 = tk.Frame(self.content, bg="#0d2b3f")
        tk.Label(p1, text="1) Choose Your Academic Track at ESEN Manouba :", bg="#0d2b3f", fg="#bff2ee", font=self.h1).pack(pady=12)
        for f in MATIERES.keys():
            rb = tk.Radiobutton(p1, text=f, variable=self.filiere, value=f, bg="#0d2b3f", fg="#e6fff7", selectcolor="#0d2b3f", font=self.normal, anchor="w", cursor="hand2")
            rb.pack(fill="x", padx=80, pady=6)
        btn = tk.Button(p1, text="Next", command=self.next_page)
        self.style_btn(btn)
        btn.pack(pady=12)
        self.frames.append(p1)

        # page 2 subjects
        p2 = tk.Frame(self.content, bg="#0d2b3f")
        tk.Label(p2, text="2)Select Your Preferred Subjects :", bg="#0d2b3f", fg="#bff2ee", font=self.h1).pack(pady=8)
        self.subject_container = tk.Frame(p2, bg="#0d2b3f")
        self.subject_container.pack(fill="both", expand=True, padx=12, pady=8)
        btn2 = tk.Button(p2, text="Next", command=self.next_page)
        self.style_btn(btn2)
        btn2.pack(pady=8)
        self.frames.append(p2)

        # dynamic question pages (3..10)
        questions = [
            ("3) What type of work EXCITES you the most?", [
                "I enjoy solving analytical and logical problems",
                "I love building things (websites, apps, features)",
                "I like working with data, numbers, and KPIs",
                "I prefer managing people and coordinating tasks",
                "I like understanding how systems connect together",
                "I enjoy creative design and user experience"
            ], "passion"),
            ("4) What is your TECHNICAL comfort level?", [
                "Strong coding skills",
                "Basic coding but good understanding of systems",
                "Better at business/strategy than technical work",
                "Very comfortable with analytical tools (Excel, PowerBI, SQL)",
                "Creative tools (Figma, Canva, UI design)"
            ], "tech_comfort"),
            ("5) What is your MAIN motivation?", [
                "High salary", "Job stability", "Remote work freedom",
                "Building my own startup", "Innovating and learning new technologies", "Working with big companies / prestige"
            ], "motivation"),
            ("6) How do you learn best?", [
                "I learn by building projects","I learn by watching tutorials","I learn by reading and analyzing",
                "I learn by teamwork","I learn by experimenting and trying things"
            ], "learning_style"),
            ("7) Problem solving preference", [
                "I enjoy complex technical challenges","I prefer structured problems with clear steps",
                "I solve problems fast but I dislike complexity","I prefer conceptual/business problems not technical ones"
            ], "problem_solving"),
            ("8) Risk tolerance", ["I can take big risks (startup mindset)","Moderate risk depending on context","I prefer stable jobs with predictable tasks"], "risk"),
            ("9) Working environment preference", ["Teamwork in large organizations","Small fast-paced tech startups","Freelance / Remote","Government / stable structure","Corporate business roles"], "work_pref"),
            ("10) Long-term career goal", ["Become a specialist (data, dev, cloud…)","Become a manager (lead teams)","Create my own company","Work abroad","Become a researcher/academic"], "long_term_goal")
        ]
        for title, opts, key in questions:
            f = tk.Frame(self.content, bg="#0d2b3f")
            tk.Label(f, text=title, bg="#0d2b3f", fg="#bff2ee", font=self.h1).pack(pady=8)
            var = self.answers[key]
            for o in opts:
                rb = tk.Radiobutton(f, text=o, variable=var, value=o, bg="#0d2b3f", fg="#e6fff7", selectcolor="#0d2b3f", font=self.normal, anchor="w", cursor="hand2")
                rb.pack(fill="x", padx=80, pady=6)
            btn = tk.Button(f, text="Next", command=self.next_page)
            self.style_btn(btn)
            btn.pack(pady=8)
            self.frames.append(f)

        # results page
        pres = tk.Frame(self.content, bg="#0d2b3f")
        tk.Label(pres, text="Results", bg="#0d2b3f", fg="#e8fbf9", font=self.title_font).pack(pady=8)
        self.results_text = tk.Text(pres, bg="#083044", fg="#eafff0", font=self.normal, bd=0, padx=10, pady=10)
        self.results_text.pack(fill="both", expand=True, padx=12, pady=8)
        btns = tk.Frame(pres, bg="#0d2b3f")
        btns.pack(pady=6)
        r1 = tk.Button(btns, text="Restart", command=self.restart); self.style_btn(r1, bg="#ff6b6e", hover="#ff8a8a", fg="white"); r1.pack(side="left", padx=6)
        r2 = tk.Button(btns, text="Copy Results", command=self.copy_results); self.style_btn(r2); r2.pack(side="left", padx=6)
        self.frames.append(pres)

    def show_page(self, idx):
        for f in self.frames: f.place_forget()
        f = self.frames[idx]
        f.place(x=12,y=12,width=956,height=566)
        self.page_index = idx
        self.progress['value'] = (idx/(len(self.frames)-1))*100

    def next_page(self):
        # validation for filiere
        if self.page_index == 1 and not self.filiere.get():
            messagebox.showwarning("You must select a specialization to continue.")
            return
        # build subjects when passing filiere
        if self.page_index == 1 and self.filiere.get():
            self.build_subjects()
        # ensure answers selected on question pages
        if 2 <= self.page_index < len(self.frames)-1:
            if 2 < self.page_index:  # question pages start from index 3 in frames
                # map page->answer key
                q_idx = self.page_index - 3
                if 0 <= q_idx < len(self.answer_keys):
                    key = self.answer_keys[q_idx]
                    if not self.answers[key].get():
                        messagebox.showwarning("You must select a specialization to continue.")
                        return
        # if last question, compute results
        if self.page_index == len(self.frames)-2:
            self.compute_and_show_results(); self.show_page(len(self.frames)-1); return
        # otherwise advance
        self.page_index += 1
        if self.page_index >= len(self.frames): self.page_index = len(self.frames)-1
        self.show_page(self.page_index)

    def build_subjects(self):
        for w in self.subject_container.winfo_children(): w.destroy()
        self.subject_vars={}
        fil=self.filiere.get()
        subs = MATIERES.get(fil, [])
        # create two-column list
        left = tk.Frame(self.subject_container, bg="#0d2b3f"); right = tk.Frame(self.subject_container, bg="#0d2b3f")
        left.pack(side="left", fill="both", expand=True, padx=6); right.pack(side="right", fill="both", expand=True, padx=6)
        for i,s in enumerate(subs):
            var = tk.IntVar(); self.subject_vars[s]=var
            cb = tk.Checkbutton(left if i%2==0 else right, text=s, variable=var, bg="#0d2b3f", fg="#e6fff7", selectcolor="#0d2b3f", anchor="w", cursor="hand2")
            cb.pack(fill="x", pady=4, padx=6)

    def compute_and_show_results(self):
        filiere=self.filiere.get()
        chosen=[s for s,v in self.subject_vars.items() if v.get()==1]
        answers_simple = {k:self.answers[k].get() for k in self.answer_keys}
        user_vec = encode_user_profile(filiere, chosen, answers_simple)
        centroids, assignments = kmeans(JOB_VECTORS, k=3, max_iter=60)
        centroid_sims = [cosine_similarity(user_vec,c) for c in centroids]
        best_cluster = centroid_sims.index(max(centroid_sims))
        job_scores=[]
        for i,job in enumerate(JOBS):
            vec=JOB_VECTORS[i]
            sim=cosine_similarity(user_vec,vec)
            cluster_boost = 0.12 if assignments[i]==best_cluster else 0.0
            filiere_boost=0.0
            tags=" ".join(job.get("tags",[])).lower()
            if filiere=="E-Business" and "ebusiness" in tags: filiere_boost+=0.08
            if filiere=="Business Intelligence (BI)" and ("bi" in tags or "data" in tags): filiere_boost+=0.10
            if filiere=="Business Information Systems (BIS)" and ("erp" in tags or "integration" in tags): filiere_boost+=0.09
            subj_boost=0.0; subj_lower=" ".join(chosen).lower()
            if any(x in subj_lower for x in ["data","analytics","tableau","dashboard"]) and any(t in job.get("tags",[]) for t in ["data","dashboard","etl"]): subj_boost+=0.06
            if "cloud" in subj_lower and any(t in job.get("tags",[]) for t in ["cloud","bigdata","infrastructure"]): subj_boost+=0.07
            if any(x in subj_lower for x in ["react","web","dev","jee"]) and any(t in job.get("tags",[]) for t in ["web","react","dev"]): subj_boost+=0.06
            total_sim = sim + cluster_boost + filiere_boost + subj_boost
            score = max(0.0, min(1.0, total_sim))*100
            job_scores.append((job,score,assignments[i]))
        job_scores.sort(key=lambda x:x[1], reverse=True)
        top5=job_scores[:5]
        # render results with professional formatting
        self.results_text.delete("1.0","end")
        header = f"Résultats PRO — {filiere}   ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n\n"
        self.results_text.insert("end",header)
        self.results_text.insert("end","Matières choisies: " + (", ".join(chosen) if chosen else "Aucune") + "\n\n")
        self.results_text.insert("end", f"Cluster utilisateur: {best_cluster}  — similarités (centroids): {', '.join(f'{s:.2f}' for s in centroid_sims)}\n\n")
        for idx,(job,score,cluster) in enumerate(top5, start=1):
            block = f"{idx}. {job['name']}  — Score: {score:.1f}/100  (cluster {cluster})\n   {job['desc']}\n   Salaire: {job['salary']}  | Remote: {job['remote']}/10  Growth: {job['growth']}/10\n\n"
            self.results_text.insert("end", block)
        suggestions = "\nSuggestions de mini-projets & modules:\n"
        if any("big" in s.lower() for s in chosen): suggestions += "- Pipeline Big Data + Dashboard (Spark/Airflow/PowerBI)\n"
        if any("intelligence" in s.lower() or "data" in s.lower() for s in chosen): suggestions += "- Projet ML: classification/regression simple\n"
        if any("react" in s.lower() or "web" in s.lower() for s in chosen): suggestions += "- App Web React + API (Flask/Django)\n"
        if any("erp" in s.lower() or "integration" in s.lower() for s in chosen): suggestions += "- Mini-projet d'intégration ERP + API\n"
        if any("security" in s.lower() for s in chosen): suggestions += "- Mini-audit sécurité basique + rapport\n"
        if suggestions.strip()== "Suggestions de mini-projets & modules:": suggestions += "- Suivre projets pratiques selon ton intérêt\n"
        self.results_text.insert("end", suggestions)
        learning_path = "\nParcours recommandé (3 étapes):\n"
        top_tags = top5[0][0]['tags'] if top5 else []
        if any(t in top_tags for t in ["data","dashboard","etl","ml"]):
            learning_path += "- 1) SQL + Python (pandas) 2) Visualisation (PowerBI/Tableau) 3) Mini-dashboard\n"
        elif any(t in top_tags for t in ["web","react","dev"]):
            learning_path += "- 1) HTML/CSS/JS 2) React + REST API 3) SPA + backend\n"
        elif any(t in top_tags for t in ["cloud","bigdata","infrastructure"]):
            learning_path += "- 1) Concepts Cloud 2) Data pipelines 3) Déployer pipeline sur cloud\n"
        else:
            learning_path += "- 1) Consolider compétences 2) Choisir mini-projet 3) Construire portfolio\n"
        self.results_text.insert("end", learning_path)
        self.progress['value']=100
        self.last_results_text = self.results_text.get("1.0","end")

    def copy_results(self):
        try:
            self.root.clipboard_clear(); self.root.clipboard_append(self.last_results_text)
            messagebox.showinfo("Copié","Les résultats ont été copiés dans le presse-papiers.")
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de copier: {e}")

    def restart(self):
        self.filiere.set("")
        for v in self.subject_vars.values(): v.set(0)
        for k in self.answer_keys: self.answers[k].set("")
        self.page_index=0; self.progress['value']=0
        self.show_page(0)

# ---------------- run app ----------------
if __name__=="__main__":
    # precompute job vectors (global)
    JOB_VECTORS = [encode_job_vector(job) for job in JOBS]
    root = tk.Tk()
    app = ProUI(root)
    root.mainloop()