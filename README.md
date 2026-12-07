# UniMER sur un sous-ensemble de MELD (CPU)

Reproduction à petite échelle de la méthode **UniMER** pour la reconnaissance des émotions dans les conversations, en texte seul, sur le jeu de données MELD.

**Auteurs :** Axel THOUMYRE, Valentine MELLONE, Hugo TSANG, Cedric GOURHANT. Projet de Deep Learning, ING5.

**Article de référence :** Qin et Anastasiu, *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026.

## Ce que fait le projet

Le projet suit les six étapes de l'énoncé :

1. Charger MELD et tirer un sous-ensemble de 800 énoncés d'entraînement et 200 de test (graine 42), en gardant le déséquilibre des classes.
2. Construire l'entrée `[CTX] contexte [UTT] énoncé [SEP]`, avec jusqu'à 3 répliques de contexte.
3. Mesurer une référence : Gemma-3-270M gelé, moyenne des états cachés, régression logistique.
4. Ajouter des adaptateurs LoRA (r = 8, α = 16) sur `q_proj`, `k_proj`, `v_proj` et `o_proj`.
5. Implémenter le pooling par prototypes de classe (une tête d'attention par émotion) et une référence à une seule tête, avec des poids de classes fondés sur le nombre effectif d'exemples.
6. Entraîner les deux variantes sur 3 graines (42, 123, 456), puis évaluer et analyser l'attention.

Deux expériences complémentaires s'y ajoutent :
- **Étape 3 bis :** ajouter des phrases d'entraînement, vraies (MELD) ou générées par un LLM ;
- **Annexe GPU :** relancer la même méthode sur MELD complet avec Google Colab.

## Contenu du dépôt

```
├── Projet_UniMER_MELD_CPU.ipynb        notebook principal (étapes 1 à 6), exécuté
├── Annexe_UniMER_MELD_GPU_Colab.ipynb  annexe : MELD complet sur GPU (Colab), exécuté
├── requirements.txt
├── data/
│   ├── subset_train.csv, subset_test.csv            sous-ensembles tirés de MELD
│   ├── donnees_llm.csv                              phrases générées par un LLM (avec exemples de MELD)
│   ├── donnees_llm_sans_exemples.csv                phrases générées par un LLM (sans exemples)
│   └── prompt_donnees_llm.md                        prompt utilisé
├── results/
│   ├── tables/       tous les tableaux (CSV)
│   ├── figures/      toutes les figures
│   ├── runs/         les 6 entraînements : scores, prédictions, poids d'attention
│   ├── runs_essai1_perte_pytorch/   première série, faussée (voir plus bas)
│   └── cache/        vecteurs de Gemma gelé pour l'étape 3 bis
└── results_gpu/      résultats de l'annexe GPU
```

## Résultats principaux

Macro-F1 sur le test (en %), moyenne ± écart-type sur 3 graines :

| Modèle | CPU : 800 / 200 énoncés | GPU : MELD complet (9 989 / 2 610) |
|---|---|---|
| Toujours « neutre » | 9,3 | 9,3 |
| Gemma gelé + régression logistique | 19,4 | 25,6 |
| Une seule tête (LoRA) | 18,6 ± 1,7 | 44,3 ± 0,4 |
| Prototypes, 7 têtes (LoRA) | 21,1 ± 3,1 | 44,7 ± 0,2 |

- **Plus de données aide beaucoup :** sur MELD complet, la macro-F1 double, et la peur et le dégoût commencent à être reconnus.
- **Les prototypes apportent très peu :** +2,5 points sur CPU (p = 0,30) et +0,4 point sur GPU (p = 0,22), jamais de façon significative. Les têtes d'attention restent presque uniformes.
- **Étape 3 bis :** ajouter 400 à 800 phrases, vraies ou générées par un LLM, améliore la macro-F1 de la référence gelée de 4 à 12 points.

À titre de comparaison, l'article obtient 58,7 % de macro-F1 sur MELD, avec un modèle de 12 milliards de paramètres, 40 répliques de contexte et une description de la vidéo.

**Un piège rencontré.** Écrire `F.cross_entropy(logits, y, weight=poids, label_smoothing=0.15)` ne donne pas la perte de l'article. Avec ces deux options ensemble, PyTorch répartit aussi le lissage selon les poids des classes, et le modèle prédit alors peur ou dégoût pour la moitié du test. Les résultats de cette première série sont gardés dans `results/runs_essai1_perte_pytorch/`. La perte utilisée ensuite pondère chaque phrase par le poids de sa vraie classe.

## Relancer les notebooks

### Notebook principal (CPU)

1. Installer les dépendances : `pip install -r requirements.txt`. Les versions indiquées sont celles qui ont été testées.
2. Accepter la licence de `google/gemma-3-270m-it` sur Hugging Face, puis se connecter avec `hf auth login`.
3. Ouvrir `Projet_UniMER_MELD_CPU.ipynb` et tout exécuter.

Les fichiers de MELD sont téléchargés automatiquement depuis le dépôt [declare-lab/MELD](https://github.com/declare-lab/MELD). Les entraînements déjà présents dans `results/runs/` sont relus au lieu d'être refaits : une exécution complète prend alors quelques minutes. Pour tout réentraîner, il faut vider `results/runs/` ; comptez environ 1 h sur un CPU à 4 cœurs.

### Annexe GPU (Google Colab)

1. Dans Colab : *Fichier > Importer un notebook*, puis choisir `Annexe_UniMER_MELD_GPU_Colab.ipynb`.
2. *Exécution > Modifier le type d'exécution* : choisir un GPU T4.
3. Ajouter son jeton Hugging Face dans les *Secrets* de Colab, sous le nom `HF_TOKEN`.
4. *Exécution > Tout exécuter* : comptez environ 1 h.

## Données

- **MELD** (Poria et al., ACL 2019) : dialogues de la série *Friends*, annotés en 7 émotions. Les sous-ensembles de `data/` en sont extraits. Les conditions d'utilisation sont celles du dépôt MELD.
- **Phrases générées** : écrites par un LLM (Claude), avec ou sans exemples de dialogues de MELD dans le prompt. Le LLM n'a jamais vu le test.
