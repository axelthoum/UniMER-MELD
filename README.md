# Emotion recognition in dialogue: reproducing UniMER on MELD

**English summary** · Deep Learning project, ECE Paris (MSc year 2) · Axel Thoumyre, Valentine Mellone, Hugo Tsang, Cédric Gourhant

Small-scale reproduction of **UniMER** (Qin & Anastasiu, EMNLP 2026), which recognises the emotion of each utterance in a conversation using prototype-guided attention pooling. We work text-only on the MELD dataset with a small language model (Gemma-3-270M) fine-tuned with **LoRA** (737,280 trainable parameters, 0.27% of the model).

**Results (test macro-F1, %, mean ± std over 3 seeds)**

| Model | CPU subset (800 / 200 utterances) | Full MELD on GPU (9,989 / 2,610) |
|---|---|---|
| Always "neutral" | 9.3 | 9.3 |
| Frozen Gemma + logistic regression | 19.4 | 25.6 |
| Single attention head (LoRA) | 18.6 ± 1.7 | 44.3 ± 0.4 |
| Prototypes, one head per emotion (LoRA) | **21.1 ± 3.1** | **44.7 ± 0.2** |

**Takeaways**

- **Data is the real lever:** on full MELD, macro-F1 doubles and rare emotions (fear, disgust) start being recognised.
- **Prototypes help only marginally** (+2.5 points on CPU, p = 0.30; +0.4 on GPU, p = 0.22): we reproduce the direction of the paper's result, not its mechanism.
- **Extra training data, real or LLM-generated**, adds 4 to 12 points to the baseline.
- We found and fixed a PyTorch pitfall that had silently corrupted our first training runs (section 10.2).

The full report below is in French.

---

# Reconnaissance des émotions : UniMER sur un sous-ensemble de MELD

Reproduction à petite échelle de la méthode **UniMER** pour reconnaître l'émotion de chaque réplique d'un dialogue. Le projet est mené en texte seul, sur le jeu de données MELD, avec un petit modèle de langue et sur CPU.

**Auteurs :** Axel THOUMYRE, Valentine MELLONE, Hugo TSANG, Cedric GOURHANT. Projet de Deep Learning, ING5.

**Article de référence :** Qin et Anastasiu, *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026.

## Sommaire

1. [En bref](#1-en-bref)
2. [Contexte et cadre](#2-contexte-et-cadre)
3. [Contenu du dépôt](#3-contenu-du-dépôt)
4. [Étape 1 : données](#4-étape-1--données)
5. [Étape 2 : entrée textuelle](#5-étape-2--entrée-textuelle)
6. [Étape 3 : référence sans adaptation](#6-étape-3--référence-sans-adaptation)
7. [Étape 3 bis : plus de données, vraies ou générées par un LLM ?](#7-étape-3-bis--plus-de-données-vraies-ou-générées-par-un-llm-)
8. [Étape 4 : LoRA](#8-étape-4--lora)
9. [Étape 5 : pooling par prototypes et poids des classes](#9-étape-5--pooling-par-prototypes-et-poids-des-classes)
10. [Étape 6 : entraînement, résultats et analyse](#10-étape-6--entraînement-résultats-et-analyse)
11. [Annexe : MELD complet sur GPU](#11-annexe--meld-complet-sur-gpu)
12. [Comparaison avec l'article](#12-comparaison-avec-larticle)
13. [Analyse critique et limites](#13-analyse-critique-et-limites)
14. [Conclusion](#14-conclusion)
15. [Reproduire les résultats](#15-reproduire-les-résultats)
16. [Références](#16-références)

## 1. En bref

Macro-F1 sur le test (en %), moyenne ± écart-type sur 3 graines :

| Modèle | CPU : 800 / 200 énoncés | GPU : MELD complet (9 989 / 2 610) |
|---|---|---|
| Toujours « neutre » | 9,3 | 9,3 |
| Gemma gelé + régression logistique | 19,4 | 25,6 |
| Une seule tête d'attention (LoRA) | 18,6 ± 1,7 | 44,3 ± 0,4 |
| Prototypes, une tête par émotion (LoRA) | **21,1 ± 3,1** | **44,7 ± 0,2** |

- **Plus de données aide beaucoup.** Sur MELD complet, la macro-F1 double, et la peur et le dégoût commencent à être reconnus.
- **Les prototypes apportent très peu.** Ils ont +2,5 points sur CPU (p = 0,30) et +0,4 point sur GPU (p = 0,22), jamais de façon significative. Leurs têtes d'attention restent presque uniformes.
- **Ajouter des données à la référence aide aussi.** Avec 400 à 800 phrases de plus, vraies ou générées par un LLM, sa macro-F1 gagne de 4 à 12 points.
- **Un piège de PyTorch** a faussé notre première série d'entraînements. Nous l'avons identifié et corrigé (section 10.2).

## 2. Contexte et cadre

La reconnaissance des émotions dans les conversations consiste à identifier l'émotion exprimée par chaque énoncé d'un dialogue. Les modèles récents ont une bonne exactitude, mais ils échouent souvent sur les émotions **rares**, comme la peur ou le dégoût. Ces émotions comptent pourtant dans des applications comme la détection de situations de crise.

L'article UniMER propose trois idées :

1. **Tout convertir en texte** : un LLM multimodal décrit la vidéo et le son, et cette description s'ajoute au texte.
2. **Un seul modèle de langue gelé, adapté par LoRA** : seules de petites matrices ajoutées au modèle sont entraînées.
3. **Une tête d'attention par émotion**, guidée par un prototype appris, pour que les émotions rares ne soient pas noyées dans une tête unique dominée par les émotions fréquentes.

Le cadre est volontairement réduit pour que tout s'exécute sur un ordinateur portable. Nos chiffres ne sont donc **pas comparables** à ceux de l'article : ce qui compte est la démarche et l'analyse.

| Élément | Article | Ce projet |
|---|---|---|
| Données | MELD, M3ED, AkaCE (13 708 énoncés pour MELD) | MELD seul : 800 énoncés d'entraînement, 200 de test |
| Modèle de base | Gemma-3-12B-it, gelé | Gemma-3-270M-it, gelé |
| LoRA | r = 64, α = 128 | r = 8, α = 16 |
| Contexte | 40 répliques | 3 répliques |
| Graines | 5 | 3 (42, 123, 456) |
| Entrée multimodale | description générée par un LLM multimodal | non réalisée (texte seul) |
| Matériel | GPU | CPU (4 cœurs), puis GPU pour l'annexe |

## 3. Contenu du dépôt

```
├── Projet_UniMER_MELD_CPU.ipynb        notebook principal (étapes 1 à 6), exécuté
├── Annexe_UniMER_MELD_GPU_Colab.ipynb  annexe : MELD complet sur GPU (Google Colab), exécuté
├── requirements.txt                    versions testées
├── data/
│   ├── subset_train.csv, subset_test.csv     sous-ensembles tirés de MELD (graine 42)
│   ├── donnees_llm.csv                       phrases générées par un LLM, avec exemples de MELD
│   ├── donnees_llm_sans_exemples.csv         phrases générées par un LLM, sans exemples
│   └── prompt_donnees_llm.md                 prompt utilisé
├── results/
│   ├── tables/                       tous les tableaux (CSV)
│   ├── figures/                      toutes les figures
│   ├── runs/                         les 6 entraînements : scores, prédictions, poids d'attention
│   ├── runs_essai1_perte_pytorch/    première série, faussée par le piège de PyTorch
│   └── cache/                        vecteurs de Gemma gelé pour l'étape 3 bis
└── results_gpu/                      résultats de l'annexe GPU (tableaux, figure, entraînements)
```

Chaque étape du notebook se termine par des **vérifications automatiques** (`assert`), et par une cellule « Lecture » qui interprète les résultats.

## 4. Étape 1 : données

MELD contient des dialogues de la série *Friends*, annotés en 7 émotions : neutre, joie, surprise, colère, tristesse, dégoût et peur. Le train complet compte 9 989 énoncés (1 038 dialogues) et le test 2 610 (280 dialogues). Nous avons vérifié automatiquement que les effectifs des 7 classes sont **identiques** à ceux du tableau 2 de l'article. Le déséquilibre est fort : il y a 17,6 fois plus d'énoncés neutres que d'énoncés de peur.

Nous tirons au hasard 800 énoncés d'entraînement et 200 de test, avec la graine 42, sans stratification ni rééquilibrage.

| Classe | MELD train complet | Sous-ensemble train | Sous-ensemble test |
|---|---|---|---|
| neutre | 4 710 (47,2 %) | 385 (48,1 %) | 97 (48,5 %) |
| joie | 1 743 (17,4 %) | 137 (17,1 %) | 24 (12,0 %) |
| surprise | 1 205 (12,1 %) | 90 (11,2 %) | 24 (12,0 %) |
| colère | 1 109 (11,1 %) | 97 (12,1 %) | 31 (15,5 %) |
| tristesse | 683 (6,8 %) | 52 (6,5 %) | 20 (10,0 %) |
| dégoût | 271 (2,7 %) | 21 (2,6 %) | 2 (1,0 %) |
| peur | 268 (2,7 %) | 18 (2,2 %) | 2 (1,0 %) |

<p align="center"><img src="results/figures/repartition_classes.png" width="650" alt="Répartition des classes dans MELD et dans le sous-ensemble"></p>

**Pourquoi garder le déséquilibre ?** C'est précisément le problème que l'article cherche à résoudre. En rééquilibrant le sous-ensemble, nous évaluerions les méthodes sur une répartition qui n'existe pas en conditions réelles, et nous effacerions l'effet que les poids de classes et les prototypes sont censés corriger.

**Conséquence pour la suite.** Le test ne contient que **2 exemples de peur et 2 de dégoût**. Un seul exemple bien ou mal classé fait varier le rappel de ces classes de 50 points : leur F1 sera très instable.

## 5. Étape 2 : entrée textuelle

Chaque énoncé est présenté avec jusqu'à 3 énoncés précédents du même dialogue : `[CTX] contexte [UTT] énoncé [SEP]`. C'est l'équation 1 de l'article, sans la partie multimodale `[MMS]`.

Deux choix d'implémentation :
- **Le contexte est pris dans le découpage complet**, et non dans le sous-ensemble. Comme celui-ci est tiré au hasard, l'énoncé précédent y serait presque toujours absent. Il n'y a pas de fuite : le contexte d'un énoncé de test vient du test, et il ne contient jamais d'étiquette.
- **Contexte vide.** Pour un énoncé qui ouvre le dialogue, nous gardons les balises sans contenu. La démo du cours écrivait le mot « none », que le modèle aurait lu comme du vrai texte.

Dans le train, 577 entrées sur 800 ont un contexte complet et 68 un contexte vide. Les entrées font 51 tokens en médiane. Une seule dépasse 128 tokens : elle est coupée **à gauche**, pour garder l'énoncé à classer, qui est à la fin.

| Exemple | Entrée | Commentaire |
|---|---|---|
| **A** surprise, contexte vide | `[CTX] [UTT] Damn! I thought that was going to be romantic as hell! [SEP]` | L'énoncé porte lui-même des indices forts de surprise : le contexte vide n'est pas gênant. |
| **B** peur, contexte complet | `[CTX] Uh... Oh, Mindy, you are so stupid. Oh, we are both so stupid. What do you mean? Smell familiar? [UTT] Oh no. [SEP]` | Seul, « *Oh no.* » est ambigu. Le contexte montre que le locuteur comprend quelque chose d'inquiétant, ce qui rend la peur plausible. Limite : les répliques sont collées sans nom de locuteur. |
| **C** neutre, contexte partiel | `[CTX] He's a keeper. How are you feeling? Oh, I'm fine. [UTT] Can I just say, I really admire what you're doing. Just raising her all alone. [SEP]` | Des mots positifs, mais une annotation neutre : l'émotion dépend du ton, que le texte seul ne restitue pas. |

## 6. Étape 3 : référence sans adaptation

Avant d'ajouter LoRA et les prototypes, nous mesurons ce que le modèle « sait déjà ». Chaque entrée passe dans **Gemma-3-270M gelé** (268 millions de paramètres), qui renvoie un vecteur de 640 nombres par token. Nous faisons la **moyenne sur les vrais tokens**, en excluant le remplissage grâce au masque d'attention, puis une **régression logistique sans pondération des classes** prédit l'émotion. Un test vérifie que le vecteur d'une phrase ne change pas quand on lui ajoute du remplissage.

| Méthode | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|
| Toujours « neutre » | 48,5 | 31,7 | 9,3 |
| Gemma gelé + régression logistique | 39,5 | 38,1 | **19,4** |

**Pourquoi l'exactitude est-elle bien plus haute que la macro-F1 ?** L'exactitude compte chaque énoncé une fois. Comme près de la moitié du test est neutre, un modèle qui reconnaît bien le neutre a une exactitude correcte même s'il rate toutes les émotions rares. La macro-F1 donne le même poids aux 7 classes : chaque classe rare dont le F1 est nul la fait baisser d'environ 1/7. « Toujours neutre » le montre de façon extrême : près de 50 % d'exactitude sans rien comprendre, mais 9,3 % de macro-F1.

La régression logistique a une exactitude **plus basse** que « toujours neutre », mais une macro-F1 **deux fois plus haute** : elle essaie de reconnaître les autres émotions. Juger sur l'exactitude seule aurait désigné le mauvais modèle. La peur et le dégoût ont un F1 nul.

## 7. Étape 3 bis : plus de données, vraies ou générées par un LLM ?

*Expérience complémentaire demandée par l'enseignante.* Si on donne plus d'exemples d'entraînement à la référence de l'étape 3, la macro-F1 augmente-t-elle ? Et des phrases **inventées par un LLM** aident-elles autant que de **vraies phrases** de MELD ?

**Protocole.** Même modèle gelé, même régression logistique, même test. Nous ajoutons 400 puis 800 phrases aux 800 d'origine, selon trois sources, qui ont exactement la même répartition ligne à ligne (même émotion, même nombre de répliques de contexte) :

| | Vraies données (MELD) | LLM avec exemples | LLM sans exemples |
|---|---|---|---|
| Origine | phrases tirées dans le reste du train de MELD, jamais dans le test | mini-dialogues écrits par un LLM (Claude) | autres mini-dialogues écrits par le même LLM |
| Ce que le LLM a vu | — | le prompt et 14 vrais dialogues du train, pour le style | le prompt seulement |

| Source | Phrases ajoutées | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|---|
| aucune (étape 3) | 0 | 39,5 | 38,1 | 19,4 |
| MELD | +400 | 42,0 | 40,7 | 27,8 |
| LLM avec exemples | +400 | 41,5 | 41,2 | 28,8 |
| LLM sans exemples | +400 | 38,0 | 37,1 | 23,7 |
| MELD | +800 | 40,5 | 39,6 | 24,0 |
| LLM avec exemples | +800 | 38,5 | 38,7 | 24,6 |
| LLM sans exemples | +800 | 42,0 | 41,6 | 31,2 |

<p align="center"><img src="results/figures/donnees_supplementaires.png" width="750" alt="Exactitude et macro-F1 selon la source et le nombre de phrases ajoutées"></p>

**Le LLM a-t-il recopié MELD ?** Nous l'avons vérifié de deux façons : la ressemblance textuelle avec la phrase la plus proche de tout MELD (TF-IDF sur des morceaux de 3 à 5 caractères), et le comportement d'un classifieur.

| Source | Similarité médiane | Phrases > 0,8 | Exactitude entre elles | Entraîné dessus → vraies phrases |
|---|---|---|---|---|
| MELD | 0,42 | 3,6 % | 40,1 % | 40,1 % |
| LLM avec exemples | 0,42 | 0,0 % | 89,9 % | 27,1 % |
| LLM sans exemples | 0,41 | 0,6 % | 87,6 % | 27,0 % |

**Lecture :**
- **Ajouter des données améliore la macro-F1, quelle que soit la source** : de 19,4 % à 23,7–31,2 %. L'exactitude bouge peu.
- **Aucune source ne l'emporte nettement** : l'ordre s'inverse entre +400 et +800, donc ces écarts relèvent du bruit du petit test. Retrouver un seul des 2 exemples de dégoût ajoute à lui seul environ 4 points de macro-F1.
- **Le LLM n'a pas recopié MELD.** Sans aucun exemple de MELD, ses phrases aident autant. Elles ne ressemblent pas plus à MELD que deux vraies phrases entre elles. Elles sont bien plus faciles à classer entre elles, et un classifieur entraîné uniquement dessus n'obtient que 27 % sur de vraies phrases.
- **Interprétation :** le LLM écrit des phrases plus « caricaturales ». Seules, elles remplacent mal de vraies données ; ajoutées aux vraies, elles apportent un gain du même ordre, pour un coût d'annotation nul.

## 8. Étape 4 : LoRA

### LoRA expliqué avec nos mots

Gemma sait déjà lire l'anglais, mais il n'a jamais appris à reconnaître des émotions. Réentraîner ses 268 millions de poids serait beaucoup trop lent sur nos ordinateurs, et avec 800 exemples, le modèle finirait surtout par apprendre nos phrases par cœur.

LoRA contourne ce problème. Les poids d'origine $W$ restent gelés. À côté de certaines matrices, on ajoute une petite correction $\Delta W$, et c'est elle seule que l'on apprend. Cette correction n'a pas besoin d'être aussi riche que la matrice entière : on l'écrit comme le produit de deux matrices très fines, $\Delta W = BA$. C'est un goulot d'étranglement : $A$ (taille $8 \times d_{in}$) compresse l'entrée en seulement $r = 8$ nombres, puis $B$ (taille $d_{out} \times 8$) les ramène à la taille de la sortie.

```math
h = W x + \frac{\alpha}{r} B A x
```

Le facteur $\alpha / r$ règle le poids de la correction. Avec $\alpha = 16$ et $r = 8$, il vaut 2, comme dans l'article. Par exemple, une matrice de 640 × 1 024 contient 655 360 poids, alors que sa correction LoRA n'en a que 8 × (640 + 1 024) = 13 312, soit 49 fois moins. Nous plaçons LoRA sur les 4 matrices de l'attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) des 18 couches, avec un dropout de 0,05.

### Nombre de paramètres entraînables

| Projection | $d_{in}$ | $d_{out}$ | Matrices | Poids d'origine (gelés) | LoRA par matrice | LoRA total |
|---|---|---|---|---|---|---|
| q_proj | 640 | 1 024 | 18 | 11 796 480 | 13 312 | 239 616 |
| k_proj | 640 | 256 | 18 | 2 949 120 | 7 168 | 129 024 |
| v_proj | 640 | 256 | 18 | 2 949 120 | 7 168 | 129 024 |
| o_proj | 1 024 | 640 | 18 | 11 796 480 | 13 312 | 239 616 |
| **total** | | | **72** | **29 491 200** | | **737 280** |

**737 280 paramètres entraînables, soit 0,27 % du modèle.** Le comptage direct, la bibliothèque peft et la formule $r \times (d_{in} + d_{out})$ donnent le même nombre. `q_proj` et `o_proj` en ont presque deux fois plus que `k_proj` et `v_proj`, parce que Gemma-3-270M a 4 têtes *query* qui se partagent une seule tête *key/value* (*grouped-query attention*). L'article atteint 2,4 % : son rang est 8 fois plus grand et il adapte aussi les couches *feed-forward*.

### Pourquoi B est-il initialisé à zéro ?

Au début, nous nous sommes demandé pourquoi ne pas tirer A et B au hasard. La réponse tient au point de départ de l'entraînement. Si $B = 0$, le produit $BA$ vaut 0 lui aussi : le modèle avec LoRA est exactement le Gemma d'origine. L'entraînement part donc d'un modèle qui comprend déjà l'anglais, et LoRA n'a plus qu'à apprendre ce qu'il faut ajouter. Avec deux matrices aléatoires, on ajouterait dès le départ un bruit qui abîmerait ce que le modèle sait.

On ne peut pas non plus mettre A à zéro : le gradient de B dépend de $Ax$, et celui de A dépend de B. Si les deux valaient 0, aucun gradient ne passerait. Avec A aléatoire et B = 0, seul B bouge au premier pas ; dès que B n'est plus nul, A apprend à son tour.

Le notebook le vérifie sur le vrai modèle :
1. à l'initialisation, les 72 matrices B sont nulles et les 72 matrices A sont aléatoires ;
2. le modèle avec LoRA donne les mêmes vecteurs que le modèle gelé, au bit près ;
3. si on remplit B au hasard, la sortie change (écart de 7,6) : LoRA est bien branché ;
4. au premier pas, le gradient de A est exactement nul, celui de B ne l'est pas.

## 9. Étape 5 : pooling par prototypes et poids des classes

### Une tête d'attention par émotion

Gemma renvoie un vecteur par token, mais le classifieur a besoin d'un seul vecteur par phrase : il faut résumer les tokens (*pooling*). UniMER donne **une tête d'attention par émotion**, pilotée par un vecteur appris, le **prototype** $p_k$. Pour chaque émotion $k$ et chaque token $t$ (équations 3 à 6 de l'article) :

```math
e_t^{(k)} = p_k^\top \tanh(W_h h_t + b_h)
\qquad
\alpha_t^{(k)} = \mathrm{softmax}_t\big(e_t^{(k)}\big)
\qquad
c_k = \sum_t \alpha_t^{(k)} h_t
\qquad
s = \mathrm{MLP}([c_1, \dots, c_7])
```

Le score $e_t^{(k)}$ mesure à quel point le token $t$ intéresse l'émotion $k$. Le softmax le transforme en poids qui somment à 1. Le résumé $c_k$ est la phrase « vue par » l'émotion $k$. Les 7 résumés sont mis bout à bout et passent dans un MLP, puis une couche linéaire $W_c s + b_c$ donne les 7 scores. Le remplissage reçoit un score de $-\infty$, donc un poids exactement nul.

**Réglages** (tableau 10 de l'article) : $W_h$ projette de 640 à 256 dimensions, les prototypes ont 256 dimensions, le MLP va de 7 × 640 à 256 puis à 640 (GELU, dropout 0,3), avec une initialisation Xavier et des prototypes tirés selon $\mathcal{N}(0 ; 0{,}02)$.

**La référence à une seule tête** (`SingleHeadAttentionPooling`) fait exactement le même calcul avec une seule tête, partagée par toutes les émotions. Seul le nombre de têtes change entre les deux variantes.

<p align="center"><img src="results/figures/schema_prototype_classe.png" width="850" alt="Schéma du calcul pour une classe"></p>
<p align="center"><em>Schéma du calcul pour une classe (le dégoût). Les valeurs sont inventées pour l'exemple.</em></p>

### Tests de vérification

Tous les tests passent, pour les deux poolings :
- chaque tête somme à 1, le remplissage reçoit un poids exactement nul, et ajouter du remplissage ne change pas la sortie, sur des tenseurs aléatoires comme sur un vrai lot de phrases de 29 à 104 tokens ;
- avec 7 prototypes identiques, les 7 têtes ont exactement la même attention : ce sont bien les prototypes qui différencient les têtes.

| Variante | LoRA | Pooling | Tête $W_c$ | Total entraînable |
|---|---|---|---|---|
| prototypes (7 têtes) | 737 280 | 1 477 504 | 4 487 | 2 219 271 |
| une seule tête | 737 280 | 492 928 | 4 487 | 1 234 695 |

La variante à prototypes a presque deux fois plus de paramètres, surtout à cause du MLP, dont l'entrée est 7 fois plus grande. Si elle gagne, une partie du gain pourrait donc venir de ces paramètres, et pas seulement de l'idée « une tête par émotion ».

### Poids des classes

Pour que le modèle ne réponde pas toujours « neutre », les erreurs sur les classes rares pèsent plus lourd dans la perte. L'article (d'après Cui et al., 2019) utilise le **nombre effectif d'exemples** :

```math
w_k = \frac{1 - \beta}{1 - \beta^{n_k}}, \qquad \beta = 0{,}9999
```

| Classe | Effectif | Nombre effectif | Poids | Inverse de la fréquence |
|---|---|---|---|---|
| neutre | 385 | 377,7 | 0,12 | 0,12 |
| joie | 137 | 136,1 | 0,33 | 0,33 |
| surprise | 90 | 89,6 | 0,51 | 0,51 |
| colère | 97 | 96,5 | 0,47 | 0,47 |
| tristesse | 52 | 51,9 | 0,88 | 0,88 |
| dégoût | 21 | 21,0 | 2,17 | 2,17 |
| peur | 18 | 18,0 | 2,53 | 2,53 |

Une erreur sur la peur compte **21 fois plus** qu'une erreur sur le neutre. Sur 800 exemples, ces poids sont **identiques à l'inverse de la fréquence** : avec β = 0,9999 et au plus 385 exemples par classe, le nombre effectif vaut presque $n_k$. La formule ne fait une vraie différence que sur de gros jeux de données : sur MELD complet, les 4 710 énoncés neutres ne comptent que pour 3 756 exemples effectifs.

## 10. Étape 6 : entraînement, résultats et analyse

### 10.1 Protocole

Nous entraînons les deux variantes avec 3 graines (42, 123, 456, les trois premières de l'article), soit 6 entraînements. La graine fixe le tirage initial des poids et l'ordre des phrases. La perte (équation 7) combine une entropie croisée pondérée par le poids de la **vraie** émotion de chaque phrase, un lissage des étiquettes (ε = 0,15) et une petite pénalité quand la prédiction est trop concentrée :

```math
L = \frac{\sum_i w_{y_i}\, \mathrm{CE}_\varepsilon(x_i)}{\sum_i w_{y_i}} + 0{,}02 \cdot \mathrm{KL}(p \,\|\, \mathrm{uniforme})
```

| Réglage | Ce projet | Article (tableau 10) |
|---|---|---|
| Optimiseur | AdamW, weight decay 0,01 | idem |
| Taux d'apprentissage | 1 × 10⁻⁴ | 5 × 10⁻⁵ |
| Calendrier | cosinus, 10 % d'échauffement | idem |
| Écrêtage du gradient | 1,0 | idem |
| Taille de lot | 8 | 2 |
| Durée | 3 époques (300 pas) | arrêt anticipé sur la macro-F1 de validation |
| Longueur maximale | 128 tokens | 1 024 tokens |

Le taux d'apprentissage est plus élevé que dans l'article, car nous faisons beaucoup moins de pas. Un entraînement prend 8 à 10 minutes sur CPU.

### 10.2 Un piège de PyTorch

L'écriture la plus simple semble être :

```python
F.cross_entropy(logits, y, weight=poids, label_smoothing=0.15)
```

Mais avec ces deux options ensemble, PyTorch **répartit aussi le lissage selon les poids des classes** : la peur et le dégoût en reçoivent l'essentiel. Notre première série d'entraînements utilisait cette écriture. Le modèle prédisait « dégoût » ou « peur » pour la moitié du test, qui n'en contient que 4, avec 14,7 % d'exactitude et 15,5 % de macro-F1.

Prédiction idéale (en %) pour une phrase neutre, selon l'écriture de la perte :

| Perte | neutre | joie | surprise | colère | tristesse | dégoût | peur |
|---|---|---|---|---|---|---|---|
| `weight` + `label_smoothing` de PyTorch | 41,6 | 2,8 | 4,3 | 4,0 | 7,4 | 18,4 | 21,5 |
| notre perte | **87,1** | 2,1 | 2,1 | 2,1 | 2,1 | 2,1 | 2,1 |

Nous avons donc écrit la perte à la main : chaque phrase est multipliée par le poids de sa vraie classe, comme dans la formule de l'article. Les résultats faussés sont gardés dans `results/runs_essai1_perte_pytorch/`. **Leçon :** vérifier le comportement d'une perte sur un cas simple avant de lancer de longs entraînements.

### 10.3 Résultats sur 3 graines

| Variante | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|
| **prototypes (7 têtes)** | 30,2 ± 2,8 | 31,5 ± 3,2 | **21,1 ± 3,1** |
| une seule tête | 29,2 ± 2,8 | 30,0 ± 2,4 | 18,6 ± 1,7 |
| Gemma gelé + régression logistique (étape 3) | 39,5 | 38,1 | 19,4 |
| Toujours « neutre » (étape 3) | 48,5 | 31,7 | 9,3 |

- **Les prototypes font un peu mieux que la tête unique** (+2,5 points de macro-F1), mais l'écart est du même ordre que les écarts-types. Selon la graine, la macro-F1 va de 18,3 à 24,4 % avec les prototypes et de 17,5 à 20,5 % avec une tête. Le test t de Welch ne conclut pas (**p = 0,30**) : on ne peut pas affirmer que les prototypes sont meilleurs.
- **L'entraînement ne bat pas nettement la référence gelée.** La baisse d'exactitude est en grande partie **voulue** : les poids de classes font moins répondre « neutre ».
- **L'entraînement est court** : la perte baisse encore à la 3ᵉ époque (de 2,2 à 1,7).

<p align="center"><img src="results/figures/f1_par_classe.png" width="750" alt="F1 par émotion"></p>

Par rapport à la référence gelée, le F1 du neutre baisse (de 59 à 39 %), mais la surprise (de 13 à 27 %), la colère (de 12 à 27 %) et le dégoût (de 0 à 11 %) sont mieux reconnus. La peur reste à 0.

### 10.4 Rapport par classe et matrice de confusion

Nous prenons la meilleure variante en macro-F1 **moyenne** (les prototypes) et sa graine **médiane** (42), et non sa meilleure graine. L'article rapporte souvent la meilleure graine sur 5, ce qui donne une image trop optimiste.

<p align="center"><img src="results/figures/matrice_confusion.png" width="450" alt="Matrice de confusion, CPU"></p>

| Classe | Précision | Rappel | F1 | Exemples |
|---|---|---|---|---|
| neutre | 66,0 | 32,0 | 43,1 | 97 |
| joie | 21,4 | 50,0 | 30,0 | 24 |
| surprise | 33,3 | 20,8 | 25,6 | 24 |
| colère | 22,6 | 45,2 | 30,1 | 31 |
| tristesse | 15,0 | 15,0 | 15,0 | 20 |
| dégoût | 0,0 | 0,0 | 0,0 | 2 |
| peur | 0,0 | 0,0 | 0,0 | 2 |

- Le modèle ne prédit **jamais** la peur ni le dégoût sur cette graine : les 4 exemples partent vers la colère et la tristesse.
- Il prédit le neutre seulement 47 fois pour 97 phrases neutres, qui partent surtout vers la joie et la colère : c'est l'effet attendu des poids de classes.
- Les confusions entre joie, surprise et colère sont nombreuses : ces émotions « fortes » se ressemblent dans des répliques courtes de sitcom.

### 10.5 Les têtes de classe regardent-elles des tokens différents ?

Nous comparons l'attention **après** l'entraînement à l'attention **au départ**, avec deux mesures : la **différence moyenne entre deux têtes**, de 0 (même attention) à 1 (aucun token en commun), et l'**entropie**, de 1 (attention uniforme) à 0 (un seul token regardé).

<p align="center"><img src="results/figures/attention_exemples.png" width="700" alt="Poids d'attention des 7 têtes sur quatre phrases"></p>

| Graine | Différence entre têtes, départ | Différence entre têtes, après | Entropie, départ | Entropie, après |
|---|---|---|---|---|
| 42 | 0,126 | 0,143 | 0,993 | 0,990 |
| 123 | 0,126 | 0,148 | 0,993 | 0,990 |
| 456 | 0,124 | 0,155 | 0,993 | 0,988 |

- **Les têtes ne se sont presque pas spécialisées** : leur attention reste presque aussi uniforme qu'au départ, et elles ne diffèrent qu'un peu plus entre elles qu'avec des prototypes tirés au hasard.
- **Les tokens qu'elles favorisent ne le sont que faiblement** (×1,3 à ×2,6 par rapport à une attention uniforme), et sans lien clair avec l'émotion de la tête : `<bos>`, « didn », « uh », morceaux de balises (détail dans `results/tables/attention_tetes.csv`).
- **Conséquence :** chaque tête fait presque une simple moyenne. L'écart avec la tête unique ne peut donc pas venir de têtes qui regarderaient des mots différents.
- **Pourquoi ?** En 300 pas avec un taux de 10⁻⁴, les prototypes, tirés au départ selon $\mathcal{N}(0 ; 0{,}02)$, bougent très peu. Gemma découpe aussi nos balises en morceaux (`[`, `CT`, `X`, `]`), car ce ne sont pas des tokens spéciaux pour lui.

### 10.6 Peut-on forcer les têtes à se spécialiser ?

Pour tester rapidement plusieurs réglages, nous n'entraînons ici que le pooling et la tête, sur les états cachés de Gemma gelé, sans LoRA (quelques secondes par entraînement, 3 graines).

| Têtes | Taux (attention) | Époques | Exactitude | Macro-F1 | Entropie | Différence entre têtes |
|---|---|---|---|---|---|---|
| 7 | 10⁻⁴ | 3 | 29,8 ± 6,3 | 19,1 ± 3,6 | 0,98 | 0,15 |
| 7 | 10⁻³ | 3 | 28,7 ± 5,6 | 19,6 ± 3,7 | 0,79 | 0,36 |
| 7 | 3 × 10⁻³ | 3 | 28,7 ± 3,1 | 17,9 ± 2,5 | 0,56 | 0,54 |
| 7 | 10⁻² | 3 | 26,3 ± 7,8 | 15,5 ± 4,1 | 0,11 | 0,29 |
| 7 | 10⁻⁴ | 6 | 34,7 ± 4,3 | 22,2 ± 3,3 | 0,98 | 0,17 |
| 7 | 10⁻⁴ | 10 | 31,8 ± 0,3 | 20,9 ± 0,4 | 0,98 | 0,17 |
| 1 | 10⁻⁴ | 3 | 27,3 ± 2,9 | 16,9 ± 1,5 | 0,83 | — |
| 1 | 10⁻⁴ | 6 | 31,5 ± 3,5 | 20,8 ± 1,9 | 0,81 | — |
| 1 | 10⁻⁴ | 10 | 31,0 ± 3,0 | 21,0 ± 2,0 | 0,85 | — |

- **On peut forcer les têtes à se spécialiser, mais cela n'améliore pas les scores.** Avec un taux de 10⁻³, les têtes diffèrent nettement plus et la macro-F1 ne bouge pas. Si on force davantage, chaque tête ne regarde plus que quelques tokens et la macro-F1 baisse.
- **Entraîner plus longtemps aide un peu**, de façon irrégulière.
- **L'avance des prototypes sur la tête unique fond avec la durée** : +2,2 points à 3 époques, +1,3 à 6, et 0 à 10. À 3 époques, elle vient probablement d'un apprentissage plus rapide, et non de têtes spécialisées.

## 11. Annexe : MELD complet sur GPU

Sur le sous-ensemble imposé, les têtes ne se spécialisent pas et l'écart entre les variantes reste dans le bruit. La démo du cours propose, comme piste « intermédiaire, demande un GPU ou plus de temps », d'utiliser la totalité de l'ensemble d'entraînement de MELD. Nous l'avons fait sur Google Colab, avec un GPU T4 (`Annexe_UniMER_MELD_GPU_Colab.ipynb`).

**Ce qui change :** les données (tout le train, 9 989 phrases, et tout le test, 2 610 phrases dont 50 de peur et 68 de dégoût) et la machine. **Ce qui ne change pas :** le modèle, l'entrée, LoRA, les deux poolings, la perte, les réglages et les 3 graines. Chaque entraînement a pris environ 9 minutes.

| Méthode | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|
| Toujours « neutre » | 48,1 | 31,3 | 9,3 |
| Gemma gelé + régression logistique | 46,2 | 44,4 | 25,6 |
| une seule tête | 60,5 ± 0,8 | 61,1 ± 0,8 | 44,3 ± 0,4 |
| **prototypes (7 têtes)** | 60,6 ± 0,7 | 61,2 ± 0,5 | **44,7 ± 0,2** |

F1 par émotion (en %), moyenne sur 3 graines :

| Variante | neutre | joie | surprise | colère | tristesse | dégoût | peur |
|---|---|---|---|---|---|---|---|
| Gemma gelé + rég. logistique | 63,5 | 36,9 | 30,7 | 26,8 | 13,9 | 4,5 | 3,1 |
| une seule tête | 75,1 | 60,2 | 56,3 | 44,9 | 36,0 | 18,4 | 19,4 |
| prototypes (7 têtes) | 75,1 | 60,1 | 55,3 | 46,0 | 36,4 | 20,6 | 19,5 |

<p align="center"><img src="results_gpu/figures/matrice_confusion_gpu.png" width="450" alt="Matrice de confusion, MELD complet"></p>

- **Plus de données change tout.** La macro-F1 double (de 21,1 à 44,7 %) et l'exactitude passe de 30 à 61 %, cette fois bien au-dessus de « toujours neutre ». Les modèles entraînés dépassent la référence gelée de 19 points. Les résultats sont aussi bien plus stables d'une graine à l'autre. Les tests diffèrent (200 et 2 610 énoncés) : la comparaison reste indicative.
- **Les émotions rares commencent à être reconnues.** Avec les prototypes, le F1 de la peur passe de 0 sur CPU à 19,5 %, et celui du dégoût de 11,1 % à 20,6 %. Sur CPU, ces 11,1 % venaient d'un seul exemple de dégoût trouvé, sur une graine sur trois. Ces deux émotions restent les plus difficiles : seules 12 phrases de peur sur 50 et 13 de dégoût sur 68 sont bien classées.
- **Les prototypes ne font toujours pas mieux qu'une seule tête** : +0,4 point de macro-F1 (p = 0,22), alors que les graines sont maintenant très stables.
- **L'attention se spécialise un peu plus que sur CPU**, mais surtout sur des tokens de structure. L'entropie descend à 0,91–0,94 et la différence entre têtes monte à 0,15–0,19. Toutes les têtes favorisent `<bos>` et la balise finale `[SEP]`, et plusieurs la ponctuation expressive « ?! » et « !! ». Explication probable : Gemma est un modèle causal, donc les derniers tokens sont les seuls qui ont « vu » toute la phrase.

## 12. Comparaison avec l'article

Les chiffres de l'article viennent de son tableau 7 (ablation sur MELD). Ce qui se compare le mieux, c'est **l'écart entre les variantes**, pas les scores absolus.

| Cadre | Prototypes | Sans prototypes / une seule tête | Écart (macro-F1) |
|---|---|---|---|
| Article : Gemma-3-12B, multimodal | 58,7 | 57,3 | +1,4 (une graine) |
| Ce projet, CPU : 800 / 200 énoncés | 21,1 ± 3,1 | 18,6 ± 1,7 | +2,5 (p = 0,30) |
| Ce projet, GPU : MELD complet | 44,7 ± 0,2 | 44,3 ± 0,4 | +0,4 (p = 0,22) |

- L'écart dû aux prototypes va **dans le même sens** que dans l'article, mais il n'est jamais significatif chez nous, et les têtes se spécialisent peu.
- L'ablation de l'article ne repose que sur une graine, et remplace les prototypes par un pooling standard à plusieurs têtes, et non par une tête unique.
- Les scores absolus restent loin de l'article (44,7 % contre 58,7 % de macro-F1 avec tout MELD). Notre modèle est 45 fois plus petit. Il voit 3 répliques de contexte au lieu de 40, sans description de la vidéo, que l'article crédite de 2,7 points de macro-F1 sur MELD. Enfin, l'entraînement est limité à 3 époques, sans arrêt anticipé.

## 13. Analyse critique et limites

**Ce que nos résultats permettent de conclure**
- **Puissance statistique :** avec 3 graines et 200 phrases de test, dont 2 de peur et 2 de dégoût, des écarts de 2 à 3 points ne se distinguent pas du hasard. L'annexe GPU, avec un test de 2 610 phrases, réduit les écarts-types sous 1 point.
- **Comparaison à paramètres inégaux :** la variante à prototypes a presque deux fois plus de paramètres que la tête unique. L'expérience 10.6 suggère que son avance vient d'un apprentissage plus rapide, et non de la spécialisation des têtes.
- **Pratiques de l'article :** meilleure graine sur 5, ablation sur une seule graine. Nous rapportons la moyenne, l'écart-type et la graine médiane.
- **Ambiguïtés de l'article :** la dimension des prototypes (ℝ^d dans le texte, 256 dans le tableau 10) et la forme exacte du terme KL (« *KL loss type : label smoothing* » dans le tableau 10). Nous avons documenté nos choix.

**Limites de notre implémentation**
- Texte seul : sans la vidéo et le son, le ton est perdu (exemple C de l'étape 2).
- Les balises `[CTX]`, `[UTT]` et `[SEP]` ne sont pas des tokens spéciaux pour Gemma, et le contexte ne contient pas le nom des locuteurs.
- Entraînement court, sans jeu de validation ni arrêt anticipé.
- Les phrases générées par un LLM sont plus caricaturales que de vraies phrases et pourraient introduire les biais du LLM.

**Questions éthiques**
- **Fiabilité sur les émotions rares :** même sur MELD complet, la peur n'est reconnue qu'une fois sur quatre. Un système de détection de crise ne devrait jamais décider seul sur cette base.
- **Biais des données :** MELD provient d'une sitcom américaine jouée par des acteurs. Les émotions y sont exagérées et culturellement situées, et l'annotation est subjective.
- **Usages intrusifs :** reconnaître les émotions peut servir à surveiller des personnes sans leur consentement.

**Pistes d'amélioration**
- Utiliser le jeu de validation de MELD pour l'arrêt anticipé.
- Déclarer les balises comme tokens spéciaux et ajouter le nom des locuteurs au contexte.
- Initialiser chaque prototype à partir des exemples de sa classe, ou ajouter une pénalité qui pousse les têtes à différer.
- Compléter les classes rares avec des phrases générées par un LLM, mêlées à de vraies phrases.

## 14. Conclusion

Nous avons reproduit à petite échelle la chaîne complète d'UniMER : données avec contexte, référence gelée, adaptateurs LoRA (737 280 paramètres, 0,27 % du modèle), pooling par prototypes et tête unique, poids des classes et perte de l'article. Chaque composant est vérifié par des tests automatiques.

À l'échelle imposée, nous retrouvons le **sens** du résultat de l'article : les prototypes sont légèrement devant la tête unique. Mais nous n'en retrouvons **pas le mécanisme** : les têtes ne se spécialisent pas, et l'écart reste dans le bruit. L'annexe GPU montre que **le vrai levier est la quantité de données** : avec tout MELD, la macro-F1 double et les émotions rares commencent à être reconnues, alors que l'apport des prototypes tombe à 0,4 point.

Le projet nous a surtout appris à juger sur la macro-F1 plutôt que sur l'exactitude, à vérifier chaque composant avant de l'entraîner, et à interpréter prudemment des écarts de quelques points sur un petit test.

## 15. Reproduire les résultats

### Notebook principal (CPU)

1. Installer les dépendances : `pip install -r requirements.txt`.
2. Accepter la licence de `google/gemma-3-270m-it` sur Hugging Face, puis se connecter avec `hf auth login`.
3. Ouvrir `Projet_UniMER_MELD_CPU.ipynb` et tout exécuter.

Les fichiers de MELD sont téléchargés automatiquement depuis le dépôt [declare-lab/MELD](https://github.com/declare-lab/MELD). Les entraînements déjà présents dans `results/runs/` sont relus au lieu d'être refaits : une exécution complète prend alors quelques minutes. Pour tout réentraîner, il faut vider `results/runs/` ; comptez environ 1 h sur un CPU à 4 cœurs.

### Annexe GPU (Google Colab)

1. Dans Colab : *Fichier > Importer un notebook*, puis choisir `Annexe_UniMER_MELD_GPU_Colab.ipynb`.
2. *Exécution > Modifier le type d'exécution* : choisir un GPU T4.
3. Ajouter son jeton Hugging Face dans les *Secrets* de Colab, sous le nom `HF_TOKEN`.
4. *Exécution > Tout exécuter* : comptez environ 1 h.

## 16. Références

- Qin, Anastasiu (2026). *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*. EMNLP 2026.
- Poria et al. (2019). *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*. ACL 2019.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- Cui et al. (2019). *Class-Balanced Loss Based on Effective Number of Samples*. CVPR 2019.
- Gemma Team, Google DeepMind (2025). *Gemma 3 Technical Report*.

Les sous-ensembles de `data/` sont extraits de MELD ; leurs conditions d'utilisation sont celles du dépôt MELD. Les phrases générées ont été écrites par un LLM (Claude), qui n'a jamais vu le test.
