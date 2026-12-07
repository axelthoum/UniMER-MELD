# Prompt utilisé pour générer les données synthétiques (expérience « données LLM »)

- **LLM** : Claude (Anthropic), via 4 agents qui ont chacun rempli 200 emplacements.
- **Emplacements** : pour chaque vrai exemple ajouté depuis MELD (expérience « vraies données »), un exemple synthétique avec **la même émotion** et **le même nombre de phrases de contexte**. Seule la source des données change entre les expériences.
- Le LLM n'a vu **aucune donnée de test**.
- **Deux versions** :
  - `donnees_llm.csv` (« LLM avec exemples ») : en plus de ce prompt, les agents ont lu 14 vrais dialogues du sous-ensemble d'entraînement, pour calibrer le style, avec la consigne de ne pas les copier ;
  - `donnees_llm_sans_exemples.csv` (« LLM sans exemples ») : les agents n'ont lu **que** ce prompt et la liste des émotions, **aucun texte de MELD**. Cette version répond à la question « le LLM a-t-il recopié MELD ? ».
- Texte du prompt (en anglais, langue des données) :

---

You are generating synthetic training data for an emotion-recognition-in-conversation dataset similar to MELD (lines from an American TV sitcom about a group of friends living in New York).

You receive a CSV of slots with columns `slot`, `emotion`, `n_context`. For **each** slot, write one short, original conversation excerpt:

- exactly `n_context` previous lines (the context, oldest first; `n_context` can be 0), then
- one **target line** whose speaker expresses the slot's `emotion`, as a human annotator of MELD would label it.

**Emotions** (MELD labels):
- `neutral`: no particular emotion; plain statements, questions, information, small talk. Must not sound happy, angry, sad, etc.
- `joy`: happiness, excitement, amusement, affection, relief, enthusiasm.
- `surprise`: astonishment or disbelief (positive or negative); often short exclamations or questions ("What?!", "You did what?", "No way!").
- `anger`: irritation, annoyance, frustration, rage, sarcasm with hostility.
- `sadness`: disappointment, hurt, grief, regret, loneliness.
- `disgust`: revulsion or contempt ("Ew!", "That's gross", strong disapproval of someone's behaviour).
- `fear`: worry, anxiety, nervousness, panic, being scared.

**Style**:
- Casual spoken American English, sitcom tone, as in real dialogue transcripts (interjections, hesitations like "Uh", "Oh", "Wait", repetitions, dashes, ellipses).
- Length like MELD: target lines have a median of about 6 words (about 8 for anger, sadness, disgust, fear); about 28% of lines have 3 words or fewer; some lines are 15–25 words. Context lines have similarly varied lengths.
- Express emotions naturally, mostly without naming them ("I'm so sad" should be rare). The context should make the target line plausible.
- Vary topics (dates, jobs, the apartment, the coffee house, family, food, money, roommates, weddings, pets, holidays, auditions…), vocabulary and sentence openings. No two target lines may be identical.
- Do **not** put speaker names before lines. First names may appear inside lines.
- Write **original** lines: never reproduce actual lines from the TV show *Friends* or from the MELD dataset.

**Output**: a UTF-8 JSON Lines file, one object per slot, in slot order:
`{"slot": <int>, "emotion": "<emotion>", "context": ["<line>", ...], "utterance": "<target line>"}`
where `context` has exactly `n_context` strings.
