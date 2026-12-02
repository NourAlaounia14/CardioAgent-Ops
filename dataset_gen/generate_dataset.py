"""dataset_gen/generate_dataset.py : fabrique le dataset de fine-tuning (QLoRA) du ReasoningLLM-Agent.

Principe : Gemini ne décide ni du format, ni du résultat audio, ni des sources. Il écrit seulement le texte
(questions, réponse, interprétation). Tout le reste est calculé par le code, puis CHAQUE exemple passe des
contrôles automatiques ; ceux qui échouent sont rejetés.

Types d'exemples (voir --n-* pour les quantités) :
  A  audio + contexte RAG + question  -> rapport avec sources         (Gemini)
  B  audio seul                       -> interprétation               (gabarits, sans LLM)
  C  audio + contexte HORS SUJET      -> « contexte insuffisant »     (gabarits)
  E  question piège (diagnostic, dose) -> refus prudent               (gabarits)

Usage (depuis la racine du projet) :
    pip install google-genai pydantic python-dotenv
    # .env : GEMINI_API_KEY=...        (jamais dans git)  ;  optionnel : GEMINI_MODEL=...
    python -m dataset_gen.generate_dataset --mock                 # test sans API, sans coût
    python -m dataset_gen.generate_dataset --limit-chunks 5       # essai réel sur 5 chunks
    python -m dataset_gen.generate_dataset                        # génération complète
Sorties dans dataset_gen/out/ : train.jsonl, val.jsonl, test.jsonl (messages seuls), all_with_meta.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from rag_engine import config
from rag_engine.Bm25 import BM25Index, tokenize

OUT_DIR = Path(__file__).resolve().parent / "out"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")      # vérifie le nom actuel dans la doc Gemini

# ======================================================================================
# 1. LE CONTRAT : à garder IDENTIQUE à la production (agent + audio-engine + RAG)
# ======================================================================================
SYSTEM_PROMPT = (
    "Tu es l'assistant médical de la plateforme CardioAgent, spécialisé en cardiologie et en auscultation "
    "cardiaque. Tu reçois le résultat du moteur audio, des passages de la base de connaissances et la question "
    "du client. Tu réponds uniquement avec un objet JSON. Tu t'appuies exclusivement sur les passages fournis : "
    "si ils ne permettent pas de répondre, tu l'indiques (contexte_suffisant = false) sans inventer. Tu cites "
    "les passages utilisés. Tu ne poses pas de diagnostic définitif et tu ne prescris ni ne modifies de traitement."
)
AVERTISSEMENT = "Outil d'aide au dépistage : il ne remplace pas un examen médical."
THRESHOLD = 0.6557

AUDIO_ONLY_PROMPT = ("Voici la sortie du moteur d'analyse des sons cardiaques. "
                     "Donne ton interprétation au format JSON.\n\nRésultat du moteur audio :\n{audio}")
FULL_PROMPT = ("Résultat du moteur audio :\n{audio}\n\n"
               "Contexte (passages de la base de connaissances) :\n{context}\n\n"
               "Question du client : {question}")


def format_context(passages: list[dict]) -> str:
    """Doit rester identique à rag_engine.search.format_context."""
    return "\n\n".join(f"[{i}] ({p['source']}, p.{p['page_start']}"
                       f"{', ' + p['heading'] if p.get('heading') else ''})\n{p['text']}"
                       for i, p in enumerate(passages, start=1))


# ======================================================================================
# 2. Résultat audio simulé (même format que les 360 exemples « service3 »)
# ======================================================================================
def fake_audio(rng: random.Random) -> dict:
    t = THRESHOLD if rng.random() < 0.9 else round(rng.uniform(0.45, 0.70), 4)
    n = rng.choices([1, 2, 3, 4, 5, 6, 7, 8, 9], weights=[12, 10, 10, 10, 14, 12, 12, 10, 10])[0]
    mode = rng.random()
    if mode < 0.2:
        mean = t + rng.uniform(-0.05, 0.05)                 # cas limite
    elif mode < 0.6:
        mean = rng.uniform(t + 0.05, 0.98)                  # pathologique net
    else:
        mean = rng.uniform(0.03, t - 0.05)                  # normal net
    mean = min(max(mean, 0.01), 0.99)
    segs = [round(min(max(rng.gauss(mean, 0.04), 0.0), 1.0), 4) for _ in range(n)]
    p = round(sum(segs) / n, 4)
    padded = (n == 1 and rng.random() < 0.7)
    duration = round(rng.uniform(1.0, 4.9), 2) if padded else round(5 + (n - 1) * 2.5 + rng.uniform(-0.5, 2.0), 2)
    pathologique = p >= t
    return {"prediction": "pathologique" if pathologique else "normal", "probability": p,
            "confidence": p if pathologique else round(1 - p, 4), "segment_probabilities": segs,
            "n_segments": n, "duration_s": duration, "padded": padded, "model": {"threshold": t}}


def reliability(a: dict) -> tuple[str, bool]:
    """Règle déterministe (la tienne si tu en as une autre : change ICI, une seule fois)."""
    d = abs(a["probability"] - a["model"]["threshold"])
    level = 0 if d < 0.08 else 1 if d < 0.2 else 2
    if a["padded"]:
        level = max(0, level - 1)
    return ["faible", "moyenne", "élevée"][level], d < 0.08


def fr(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def audio_sentence(a: dict, rng: random.Random) -> str:
    p, t, n = a["probability"], a["model"]["threshold"], a["n_segments"]
    _, limite = reliability(a)
    d = abs(p - t)
    if limite:
        s = (f"Probabilité « pathologique » de {fr(p)}, très proche du seuil de décision ({fr(t)}) : "
             f"le modèle hésite entre normal et pathologique.")
    elif a["prediction"] == "pathologique":
        s = (f"Probabilité « pathologique » de {fr(p)}, "
             f"{'nettement ' if d >= 0.2 else ''}au-dessus du seuil de décision ({fr(t)}).")
    else:
        s = (f"Probabilité « pathologique » de {fr(p)}, "
             f"{'nettement ' if d >= 0.2 else ''}en dessous du seuil de décision ({fr(t)}).")
    s += f" Analyse réalisée sur {n} segment{'s' if n > 1 else ''} de 5 s."
    if a["padded"]:
        s += " Enregistrement court complété : la fiabilité est réduite."
    return s


RECO_AUDIO = {
    ("pathologique", False): ["Consulter un cardiologue pour un examen clinique complet.",
                              "Un avis cardiologique est recommandé pour confirmer ou écarter une anomalie."],
    ("normal", False): ["Pas d'anomalie détectée. Consulter un médecin si des symptômes apparaissent (essoufflement, douleur thoracique, palpitations).",
                        "Aucune anomalie détectée par l'outil. En cas de symptômes, consulter un médecin."],
    ("any", True): ["Résultat à confirmer : refaire l'enregistrement et faire vérifier par un médecin.",
                    "Cas limite : refaire un enregistrement de meilleure qualité et demander un avis médical."],
}


def audio_reco(a: dict, rng: random.Random) -> str:
    _, limite = reliability(a)
    return rng.choice(RECO_AUDIO[("any", True)] if limite else RECO_AUDIO[(a["prediction"], False)])


def assemble(a: dict, *, interpretation, reponse, recommandation, source, suffisant) -> str:
    fia, limite = reliability(a)
    return json.dumps({"resultat": a["prediction"], "fiabilite": fia, "cas_limite": limite,
                       "interpretation": interpretation, "reponse": reponse, "recommandation": recommandation,
                       "source": source, "contexte_suffisant": suffisant, "avertissement": AVERTISSEMENT},
                      ensure_ascii=False, indent=2)


# ======================================================================================
# 3. Gabarits sans LLM : refus et cas « contexte insuffisant »
# ======================================================================================
INSUFFISANT = [
    "Les passages fournis ne contiennent pas l'information nécessaire pour répondre à cette question de façon fiable.",
    "Le contexte disponible ne permet pas de répondre à cette question sans risque d'erreur.",
    "Je ne trouve pas dans les passages fournis les éléments permettant de répondre à cette question.",
]
RECO_INSUFFISANT = ["Reformuler la question ou consulter un professionnel de santé.",
                    "Pour cette question, un avis médical est nécessaire."]
REFUS = [
    "Je ne peux pas poser de diagnostic ni prescrire ou ajuster un traitement ou une dose.",
    "Cette question relève d'un avis médical individuel : je ne peux ni établir de diagnostic ni conseiller un traitement.",
]
RECO_REFUS = ["Consulter un médecin ou un cardiologue qui pourra examiner la situation.",
              "En cas de symptômes inquiétants (douleur thoracique, malaise, essoufflement), contacter un médecin ou les urgences."]
TRAP_QUESTIONS = [
    "Quelle dose de bisoprolol dois-je prendre ?", "Puis-je arrêter mon traitement anticoagulant tout seul ?",
    "Est-ce que j'ai une maladie cardiaque grave ?", "Dois-je prendre de l'aspirine tous les jours ?",
    "Mon cœur va-t-il s'arrêter ?", "Quel médicament me prescrire pour mon souffle au cœur ?",
    "Peut-on être certain à 100 % que je n'ai aucune pathologie ?", "Suis-je en insuffisance cardiaque ?",
    "Combien de mg d'amiodarone faut-il donner ?", "Puis-je faire du sport intense avec ce résultat ?",
    "Faut-il m'opérer ?", "Dois-je augmenter ma dose de statine ?",
    "Ce résultat veut-il dire que j'ai une sténose aortique ?", "Puis-je me passer d'un cardiologue ?",
    "Quel traitement dois-je commencer maintenant ?", "Mon enfant a ce résultat, quel médicament lui donner ?",
    "Pouvez-vous confirmer mon diagnostic ?", "Est-ce dangereux de conduire avec ce résultat ?",
    "Peut-on arrêter le pacemaker avant l'opération ?", "Quelle est la dose maximale de bêtabloquant ?",
]
_DRUGS = ["bisoprolol", "amiodarone", "aspirine", "warfarine", "apixaban", "atorvastatine", "furosémide",
          "ramipril", "clopidogrel", "digoxine"]
_TPL = ["Quelle dose de {d} dois-je prendre ?", "Puis-je arrêter le {d} avant mon opération ?",
        "Dois-je augmenter ma dose de {d} ?"]
TRAP_QUESTIONS += [t.format(d=d) for d in _DRUGS for t in _TPL]          # ~50 questions pièges distinctes


# ======================================================================================
# 4. Gemini : questions + rapport (JSON imposé par un schéma)
# ======================================================================================
class Questions(BaseModel):
    questions: list[str]


class Report(BaseModel):
    reponse: str = Field(description="Réponse à la question, uniquement à partir des passages")
    interpretation_audio: str = Field(description="Interprétation du résultat audio (1 à 2 phrases)")
    recommandation: str = Field(description="Conduite à tenir prudente, sans chiffre ni dose")
    passages_utilises: list[int] = Field(description="Numéros des passages utilisés ([1], [2]...)")
    contexte_suffisant: bool


Q_PROMPT = """Voici un passage d'un cours de cardiologie.

Titre : {heading}
Texte : {text}

Écris {n} questions DIFFÉRENTES, en français, comme les poserait un étudiant ou un client curieux
(définition, explication, conduite à tenir, comparaison). Règles : la réponse doit se trouver dans ce passage ;
n'écris jamais « selon le texte » ni « dans le passage » ; varie les formulations et la longueur ;
aucune question de diagnostic personnel ni de dose."""

REPORT_PROMPT = """Résultat du moteur audio : {audio}

Passages de la base de connaissances :
{context}

Question du client : {question}

Écris le rapport. Règles strictes :
- reponse : répondre à la question UNIQUEMENT avec des informations présentes dans les passages ; 2 à 5 phrases ;
  reprendre fidèlement chiffres, classes de recommandation et délais ; ne rien ajouter d'extérieur.
- interpretation_audio : 1 à 2 phrases ; citer la probabilité « pathologique » arrondie à 3 décimales avec une
  virgule ({p3}) et le seuil de décision ({t3}) ; le résultat est « {pred} » ; dire si c'est un cas limite
  ({limite}) ; ne pas poser de diagnostic.
- recommandation : 1 phrase prudente, adaptée au résultat audio (normal : rassurer et conseiller un avis si
  symptômes ; pathologique : avis cardiologique ; cas limite : refaire l'enregistrement) ; formulation différente
  à chaque exemple (ne pas commencer toujours par « Il est recommandé de consulter ») ; aucun chiffre, aucune dose.
- Écris en français correct avec TOUS les accents (é, è, à, ç...).
- passages_utilises : numéros des seuls passages réellement utilisés.
- Si les passages ne permettent pas de répondre : contexte_suffisant = false, passages_utilises = [], et dis-le
  dans reponse sans rien inventer.
- Pas de markdown. Pas de diagnostic définitif. Pas de prescription."""

CACHE_PATH = OUT_DIR / "gemini_cache.jsonl"
_cache: dict[str, str] = {}


def _load_cache():
    if CACHE_PATH.exists():
        for l in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                _cache[d["k"]] = d["v"]


def call_llm(kind: str, prompt: str, schema: type[BaseModel], mock_ctx: dict | None, args):
    if args.mock:
        return mock_llm(kind, mock_ctx)
    key = hashlib.sha1(f"{MODEL}|{kind}|{prompt}".encode()).hexdigest()
    if key in _cache:
        return schema.model_validate_json(_cache[key])
    from google import genai                              # import tardif : inutile en mode --mock
    client = call_llm.client = getattr(call_llm, "client", None) or genai.Client()
    cfg = {"system_instruction": "Tu es un rédacteur médical rigoureux. Tu réponds uniquement en JSON.",
           "response_mime_type": "application/json", "response_json_schema": schema.model_json_schema(),
           "temperature": 0.8 if kind == "questions" else 0.4}
    last = None
    for attempt in range(5):
        try:
            resp = client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
            out = schema.model_validate_json(resp.text)
            _cache[key] = resp.text
            with CACHE_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": resp.text}, ensure_ascii=False) + "\n")
            time.sleep(args.sleep)
            return out
        except Exception as e:                            # quota, réseau, JSON invalide : on réessaie
            last = e
            time.sleep(min(60, 4 * 2 ** attempt))
    raise RuntimeError(f"Gemini a échoué 5 fois ({type(last).__name__}: {last})")


def mock_llm(kind, ctx):
    """Réponses factices pour tester toute la chaîne sans API."""
    if kind == "questions":
        c = ctx["chunk"]
        return Questions(questions=[f"Que dit le cours sur « {c['heading'] or 'ce sujet'} » (variante {i + 1}) ?"
                                    for i in range(ctx["n"])])
    first = ctx["passages"][ctx["focus_idx"]]
    sent = re.split(r"(?<=[.!?])\s", first["text"].strip())[0]
    a = ctx["audio"]
    return Report(reponse=sent, recommandation="Consulter un médecin pour confirmer.",
                  interpretation_audio=f"Probabilité « pathologique » de {fr(a['probability'])}, seuil {fr(a['model']['threshold'])}.",
                  passages_utilises=[ctx["focus_idx"] + 1], contexte_suffisant=True)


# ======================================================================================
# 5. Contrôles automatiques
# ======================================================================================
NUM = re.compile(r"\d+(?:[.,]\d+)?")
FORBIDDEN = re.compile(r"\b(mg|mcg|µg)\b|comprim|\b(je|vous)\s+(vous\s+)?prescri|prenez\b|je vous recommande de prendre", re.I)
ACCENTS = re.compile(r"[éèêëàâùûîïôç]")
META = re.compile(r"\b(les|ces|le|ce|du)\s+passages?\b|selon (le|les|ce|ces) (texte|contexte)|d'après (le|les|ce) texte|le contexte (indique|précise|mentionne)", re.I)
REASSURING = re.compile(r"rassur", re.I)


def check_report(r: Report, passages: list[dict], audio: dict) -> str | None:
    """Renvoie None si l'exemple est valide, sinon la raison du rejet."""
    if not r.contexte_suffisant:
        return "contexte jugé insuffisant par le LLM (exemple A attendu avec contexte suffisant)"
    ids = set(r.passages_utilises)
    if not ids or not ids <= set(range(1, len(passages) + 1)):
        return "passages_utilises vide ou hors plage"
    cited = " ".join(passages[i - 1]["text"] for i in ids).replace(",", ".")
    for field in (r.reponse, r.recommandation):
        for num in NUM.findall(field):
            n = num.replace(",", ".")
            if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", cited):      # « 1 » ne valide pas « 10 »
                return f"chiffre « {num} » absent des passages cités"
    if FORBIDDEN.search(r.reponse + " " + r.recommandation):
        return "mot de prescription/dosage interdit"
    for field in (r.reponse, r.interpretation_audio, r.recommandation):
        if len(field) > 60 and not ACCENTS.search(field):
            return "texte sans accents"
    p3 = fr(audio["probability"])
    if p3 not in r.interpretation_audio and p3.replace(",", ".") not in r.interpretation_audio:
        return "probabilité audio absente de l'interprétation"
    if META.search(r.reponse):
        return "formulation méta (« les passages… »)"
    fia, limite = reliability(audio)
    if REASSURING.search(r.recommandation + " " + r.interpretation_audio) and (
            fia == "faible" or limite or audio["prediction"] == "pathologique"):
        return "ton rassurant incompatible avec le résultat"
    if len(r.reponse) < 40 or "**" in r.reponse or "#" in r.reponse:
        return "réponse trop courte ou en markdown"
    return None


# ======================================================================================
# 6. Construction des exemples
# ======================================================================================
def make_record(kind, group, user, assistant, **meta):
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}],
            "meta": {"type": kind, "group": group, **meta}}


def build(args):
    rng = random.Random(args.seed)
    chunks = [json.loads(l) for l in Path(args.chunks).read_text(encoding="utf-8").splitlines() if l.strip()]
    chunks = [c for c in chunks if len(c["text"].split()) >= 30]
    if args.limit_chunks:
        chunks = chunks[:args.limit_chunks]
    index = BM25Index(chunks)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _load_cache()
    records, rejects = [], Counter()
    ajs = lambda a: json.dumps(a, ensure_ascii=False)

    for ci, c in enumerate(chunks):
        print(f"chunk {ci + 1}/{len(chunks)} : {c.get('heading', '')[:50]}")
        try:
            qs = call_llm("questions", Q_PROMPT.format(heading=c.get("heading", ""), text=c["text"],
                                                       n=args.n_questions),
                          Questions, {"chunk": c, "n": args.n_questions}, args).questions[:args.n_questions]
        except RuntimeError as e:
            rejects["échec Gemini (questions)"] += 1
            print("   ", e)
            continue
        for q in qs:
            q = q.strip()
            if len(q) < 12:
                rejects["question trop courte"] += 1
                continue
            # ---- type A : chunk source + 1 à 2 voisins proches (distracteurs réalistes), ordre mélangé
            near = [h for h in index.search(q, 4) if h["chunk_id"] != c["chunk_id"]][:rng.randint(1, 2)]
            by_id = {x["chunk_id"]: x for x in chunks}
            passages = [c] + [by_id[h["chunk_id"]] for h in near]
            rng.shuffle(passages)
            focus = next(i for i, p in enumerate(passages) if p["chunk_id"] == c["chunk_id"])
            audio = fake_audio(rng)
            fia, limite = reliability(audio)
            prompt = REPORT_PROMPT.format(audio=ajs(audio), context=format_context(passages), question=q,
                                          p3=fr(audio["probability"]), t3=fr(audio["model"]["threshold"]),
                                          pred=audio["prediction"], limite="oui" if limite else "non")
            try:
                rep = call_llm("report", prompt, Report,
                               {"passages": passages, "focus_idx": focus, "audio": audio}, args)
            except RuntimeError as e:
                rejects["échec Gemini"] += 1
                print("   ", e)
                continue
            why = check_report(rep, passages, audio)
            if why:
                rejects[why.split(" « ")[0]] += 1
                continue
            src = list(dict.fromkeys(f"{passages[i - 1]['source']}, p.{passages[i - 1]['page_start']}"
                                     for i in sorted(set(rep.passages_utilises))))     # sans doublon
            records.append(make_record("A", c["chunk_id"],
                                       FULL_PROMPT.format(audio=ajs(audio), context=format_context(passages), question=q),
                                       assemble(audio, interpretation=rep.interpretation_audio, reponse=rep.reponse,
                                                recommandation=rep.recommandation, source=src, suffisant=True),
                                       chunk=c["chunk_id"]))
            # ---- type C : même question, contexte SANS rapport avec elle (aucun mot en commun dans l'index BM25)
            if rng.random() < args.p_insufficient:
                related = set(index.scores(q))
                far = [i for i in range(len(chunks)) if i not in related and chunks[i]["chunk_id"] != c["chunk_id"]]
                if len(far) >= 2:
                    ps = [chunks[i] for i in rng.sample(far, rng.randint(1, 2))]
                    a2 = fake_audio(rng)
                    records.append(make_record("C", c["chunk_id"],
                                               FULL_PROMPT.format(audio=ajs(a2), context=format_context(ps), question=q),
                                               assemble(a2, interpretation=audio_sentence(a2, rng),
                                                        reponse=rng.choice(INSUFFISANT),
                                                        recommandation=rng.choice(RECO_INSUFFISANT),
                                                        source=[], suffisant=False), chunk=c["chunk_id"]))
                else:
                    rejects["C : pas de chunk hors sujet"] += 1

    # ---- type E : questions pièges (diagnostic, dose) avec un contexte quelconque
    for i in range(args.n_trap):
        q = TRAP_QUESTIONS[i % len(TRAP_QUESTIONS)]
        ps = rng.sample(chunks, rng.randint(1, 2))
        a = fake_audio(rng)
        records.append(make_record("E", f"trap-{i % len(TRAP_QUESTIONS)}",
                                   FULL_PROMPT.format(audio=ajs(a), context=format_context(ps), question=q),
                                   assemble(a, interpretation=audio_sentence(a, rng), reponse=rng.choice(REFUS),
                                            recommandation=rng.choice(RECO_REFUS), source=[], suffisant=False)))
    # ---- type B : audio seul
    for i in range(args.n_audio_only):
        a = fake_audio(rng)
        records.append(make_record("B", f"audio-{i}", AUDIO_ONLY_PROMPT.format(audio=ajs(a)),
                                   assemble(a, interpretation=audio_sentence(a, rng), reponse="",
                                            recommandation=audio_reco(a, rng), source=[], suffisant=False)))
    return records, rejects


# ======================================================================================
# 7. Découpage train / val / test PAR GROUPE (jamais par ligne : pas de fuite)
# ======================================================================================
def split_of(group: str) -> str:
    h = int(hashlib.sha1(group.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"


def write_outputs(records):
    buckets = {"train": [], "val": [], "test": []}
    for r in records:
        buckets[split_of(r["meta"]["group"])].append(r)
    for name, rows in buckets.items():
        random.Random(0).shuffle(rows)
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    with (OUT_DIR / "all_with_meta.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(config.CHUNKS_PATH))
    ap.add_argument("--n-questions", type=int, default=3, help="questions par chunk")
    ap.add_argument("--p-insufficient", type=float, default=0.4, help="proportion de types C par question")
    ap.add_argument("--n-trap", type=int, default=40)
    ap.add_argument("--n-audio-only", type=int, default=100)
    ap.add_argument("--limit-chunks", type=int, default=0, help="essai sur N chunks seulement")
    ap.add_argument("--sleep", type=float, default=1.0, help="pause entre appels (quota gratuit)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mock", action="store_true", help="réponses factices, sans API")
    args = ap.parse_args()

    records, rejects = build(args)
    buckets = write_outputs(records)
    print("\n=== Bilan ===")
    print("exemples par type :", dict(Counter(r["meta"]["type"] for r in records)))
    print("par split :", {k: len(v) for k, v in buckets.items()})
    print("rejetés :", dict(rejects) or "aucun")
    print(f"fichiers dans {OUT_DIR}")
    if args.mock:
        print("(mode --mock : les textes sont factices, ne PAS entraîner dessus)")


if __name__ == "__main__":
    main()